# linktools-ai

`linktools-ai` requires Python >= 3.11 and provides the Agent runtime layer for LinkTools. The public composition model is intentionally small:

```text
Runtime.open(namespace, storage=..., features=...)
    -> owned Persistence: namespace, tenant and storage
    -> optional Agent features: Agent / Session / Execution / Recovery
    -> await runtime.tasks.create(*definitions): TaskEngine
    -> await runtime.evaluations.create(engine): Evaluations
    -> runtime.history: retained readback
```

The [entry-point and handle guide](docs/runtime-entrypoints.md) gives the return-type matrix,
principal and lifecycle rules, and a complete offline start/result/cancel/recovery example.
The [storage layout](docs/storage-layout.md) documents database bodies, file attachments,
table ownership and the remaining cost boundaries.

The main ownership rules are:

- `Runtime.open` owns application composition and closes its bound domains before its Persistence. Advanced callers can use `Runtime.open(persistence=...)` to borrow an independently opened Persistence without closing it. Neither requires a filesystem Workspace.
- `Workspace` owns paths and policy; it is not a persistence identity.
- `AssetStore` stores raw asset bytes. It does not interpret declarations.
- `RuntimeFeatures` is the only public registration/discovery composition unit. It supplies a live declaration source for direct registrations and every Asset loader kind, and can provide Workspace configuration or an execution workspace factory independently. Each resolution validates its Asset versions without freezing later discovery.
- `AgentSpec` is a runtime-independent Agent declaration.
- `AgentCompiler` is the sole Agent-level selector. It resolves model, tool, Skill, MCP, capability, and Subagent candidates. Runtime uses current declarations and the admitted Agent selectors/filter at each model step and call, while a recorded call keeps its original identity and effect receipt.
- `Runtime` composes Agent, Task and Evaluation execution through one application lifecycle. `features=None` leaves Agent execution disabled; Task-only applications need no model declarations. TaskEngine, History, Snapshot and Evaluations retain independent advanced entry points.
- `runtime.agents.get(id)` returns a Runtime-bound `Agent`; it does not compile or register new definitions.
- `AgentBinding` is created per execution and pins the exact durable semantics, including the output contract.
- `Session` is bound to `AgentSpec.id`; retry/recovery remain pinned to the exact historical execution binding.

Standalone execution owners are available from their domain packages:

```python
from linktools.ai.task import Task, TaskGraph
from linktools.ai.task.engine import TaskEngine, TaskGraphRun
from linktools.ai.evaluation import EvaluationSpec
from linktools.ai.evaluation.engine import Evaluations, EvaluationRun
```

The domain roots expose definitions and value contracts without loading execution
infrastructure. The `engine` subpackages own execution over borrowed persistence;
ordinary applications continue using `runtime.tasks.create` and
`runtime.evaluations.create` without an additional context or wrapper.

## Application capability filtering

`RuntimeFeatures(..., filter=...)` accepts an optional synchronous
`Callable[[AgentSpec, CapabilityContribution], bool]`. The compiler invokes it on
current `agent` (delegation target), `tool`, `skill`, `mcp` and generic `capability`
contributions before resolving existing Agent selectors. The root Agent itself is
not a delegation candidate. A child is compiled against its own Agent declaration.
The callback may inspect public declaration metadata; the SDK does not reserve
business metadata keys, prescribe a type/tag system or serialize the callback.

```python
from linktools.ai.runtime import Runtime, RuntimeFeatures


def available(agent, contribution):
    if contribution.kind != "skill":
        return True
    required = contribution.contract.get("metadata", {}).get("applies_to")
    return required is None or bool(set(required) & set(agent.metadata.get("tags", [])))

group = RuntimeFeatures("application", filter=available)
async with Runtime.open("application", storage=storage,
    features=group,
) as runtime:
    ...
```

`AgentCompiler.filter_capabilities(spec, resolution.contributions,
capability_filter=available)` exposes the same candidate filtering for host
inspection after `resolution = await group.resolve()`. It returns visible
declarations, not a fully resolved executable toolset; a management catalog
need not materialize Workspace tools. Keep the unfiltered resolution for
administrative inspection of that point in time.

The live source retains its in-process filter without serializing callback code
into Assets or execution bindings. Configure it on `RuntimeFeatures` or assign `group.filter = callback`; its
callback sees current candidate metadata at each selection boundary. Replacing
fields on an inspection result does not change Runtime configuration, and the
result is not a valid Runtime input. `Runtime.open` has no separate filter parameter.

`RuntimeFeatures` owns Agent prompt limits:
`RuntimeFeatures("application", limits=PromptLimits(...))`. Pass that declaration
or its borrowed source to `Runtime.open(features=...)`. The application authorization policy belongs to
`Runtime.open(..., authorization=policy)` and is shared by its bound domains.
Independently opened History and TaskEngine accept `authorization=policy` too.
Storage routes and tenant identity come from Persistence. The policy instance
remains in process; it is not serialized as an execution identity.
Omitting authorization uses the Runtime tenant policy. Prompt limits constrain
model context and are separate from TaskGraph and snapshot limits.

For a fixed MCP response fixture, register
`ToolResponsesCapability(ToolResponseFixture(ref, reader))` from
`linktools.ai.capability` before the run. The fixture
keeps its immutable Asset reference and borrowed reader. `Runtime.open` has no
separate prompt-limit or tool-response arguments.

With no callback, existing selection behavior is unchanged. Wildcard selectors
expand the remaining candidates; explicit selectors remain valid when their named
resource is currently absent, allowing later additions without expanding permissions.
Callback exceptions propagate and non-boolean results are rejected. Use a pure,
deterministic callback over declarations and stable application inputs. Business tool, MCP and Skill candidates are current at each model step and call.
This is applicability filtering, not an authorization or OS isolation boundary.
MCP filtering is per server; existing tool selectors still restrict its dynamic
tools. Generic capabilities are filtered as whole contributions. Repository rules,
Task definitions and DAG nodes are separate domains, not capability candidates.

The compiled selection feeds instructions, toolsets and Subagent delegation.
New runs resolve the complete current declarations and native capability hooks.
Within a run, business tools, MCP servers and Skills resolve from the same live
source at each model step and call, with the admitted Agent selectors and current
filter. Loader replacements and newly added declarations do not require a new
Runtime. An inspection result is not an execution freeze or a Runtime input.
Previously admitted calls, retained tool results and durable effect receipts keep
their original identity and content. Recovery does not replace an observed result
with a newly resolved tool or repeat an unknown external effect. Agent metadata
is retained for later filtering without entering the semantic binding digest.

## Shared run budgets

Use `RunBudget` at Agent, Session, or TaskGraph admission to share request/tool
counts, observed tokens, and an admission deadline across the execution tree.
See [shared run budgets](docs/run-budgets.md) for concurrency, unknown usage,
continuation, and durable recovery guarantees.

## Application defaults

Place host-owned behavior defaults in the named domains of
`RuntimeFeatures(defaults=...)`. Explicit operation parameters take precedence;
omitting both keeps the SDK's built-in behavior. For example:

```python
features = RuntimeFeatures(defaults={
    "task": {"stream_reconnect_attempts": 3, "model_refresh_interval_seconds": 2.0},
    "stream": {"close_timeout_seconds": 5.0},
})
```

Task observer reconnect applies to strict stream observation
(`raise_on_stream_error=True`); an explicit zero turns reconnect off for that wait.
The stream close timeout is a cleanup budget, not an execution deadline. It
applies to Runtime-bound execution, session, task and evaluation observers.
`stream.live_buffer_max_bytes` sets the process-local Execution replay buffer
budget; the default is 1 MiB. It does not change shared stream retention.
`trace.batch_size` and `trace.flush_interval` fill omitted batch timing on
Trace declarations for independent Runtime executions; explicit commit timing
takes precedence. Native Session Trace staging does not use these batch options.

In a retained Session Trace, **Open subagent** resolves a recorded delegation
against authorized child executions only when opened. It uses the exact parent
turn and tool call, and does not depend on retained idempotency receipts. A
recovered turn may have no captured Session Trace; this action does not
reconstruct missing events.
Runtime and standalone entry points read the same namespaced dictionary,
`linktools.ai.core.defaults.DEFAULTS`. For example,
`DEFAULTS["task"]["stream_reconnect_attempts"]` shows the SDK's built-in value.
Treat this dictionary as a reference; override it per Runtime with
`RuntimeFeatures(defaults=...)` or pass options to a standalone engine.
The `model_transport` section describes standalone binding defaults; override
those on `create_model_binding`, not on a Runtime that borrows the binding.
For the cleanup timeout and reconnect count, omit the argument or pass
`linktools.types.MISSING` to inherit the default. `None` is not a numeric setting.
Keep authorization, backend resources, per-run budgets, and durable graph
declarations in their owning APIs rather than placing them in defaults.

## Turn phase diagnostics

Canonical Session phase logs are off unless enabled in Runtime defaults:

```python
features = RuntimeFeatures("application", defaults={"session": {"phase_logging": True}})
```

This option is set by the Runtime host. The built-in CLI does not read it
from workspace configuration, and global debug logging does not enable it.

Filter INFO records containing `Turn phase:` by `turn_id` and `generation`.
For HTTP requests that have not yet been admitted, use `correlation_id` from
the `http_accepted` line to find the request-body and attachment stages.
CPU and RSS are process-wide samples; concurrent requests contribute to the
same process CPU delta. RSS is available on Linux. Phase records contain
no prompt, attachment body, file path, tool arguments or model output.

## Runtime-wide capabilities

Register native Pydantic AI behavior through the same `RuntimeFeatures` used for
Agent declarations. The default `scope="runtime"` applies host policy to every
Runtime-owned Agent run,
independently of `allow_capabilities` and `RuntimeFeatures.filter`. Use explicit
`scope="agent"` for selectable behavior included in durable Agent bindings:

```python
group.capability(global_rate_limit, id="host.rate-limit")
async with Runtime.open("application", storage=storage,
    features=group,
) as runtime:
    ...
```

A host can define its own `GlobalRateLimit` using native model/tool hooks, shared
state and request/usage metadata. See [Runtime-wide capabilities](docs/runtime-capabilities.md)
for a runnable RPM/TPM example, streaming/cancellation behavior, quota accounting
and provider retry boundaries.

Context retention, interrupted-run recovery and detailed trace are independent
Runtime-scoped opt-ins: `defaults["execution"]["retain_history"] = True`,
`defaults["execution"]["checkpoints"] = True`, and `TraceCapability()`. Durable storage alone enables
none of these optional guarantees. `Runtime.open(..., metrics=dataset)` independently enables automatic
Agent observations and supplies the dataset to Runtime-bound Task engines for
Task and evaluation execution observations. Each producer owns its recorder
and drain lifecycle; the shared dataset remains caller-owned. `runtime.metrics`
reports only currently owned producers, not cumulative closed-recorder counters;
closing a bound Task engine drains its recorder and releases it from the Runtime. Historical
observations remain in the shared dataset. Task and Evaluation
need no capability wrappers. Session metadata and display history
are enabled by the default `SessionCapability`; use `SessionCapability(enabled=False)`
to disable them explicitly. Conversation adds retained model context for future turns
and execution forks. Execution commit timing belongs to
`RuntimeFeatures(execution_commit=CommitPolicy.sync())`, using `CommitPolicy` from
`linktools.ai.core`. See [feature guarantees and commit
boundaries](docs/runtime-capabilities.md#optional-execution-persistence).

## Evaluation

See [Task graph authoring](docs/task-graphs.md) for typed JSON results, conditional branches, batch expansion, collection, and submission-time diagnostics.

Use `await runtime.evaluations.create(engine)` to evaluate Tasks, Agent-backed Tasks, and native TaskGraphs with retained evidence, rule/model/human scorers, rescoring, and paired reports. See the [evaluation guide](docs/evaluation.md) for an offline end-to-end example and the capture, comparison, authorization, and retention contracts.

## 1. Run a workspace

### Command line

```bash
ai-run "review this change" --project /workspace/project --model gpt-4o-mini
python3 -m linktools ai run "review this change" --project /workspace/project --model gpt-4o-mini
```

Useful options:

- `--model-api` selects `openai` (default), `openai-responses`, or `anthropic`. This is the wire protocol, not a vendor/model-name guess. The same option works for `ai-run`, `ai-acp`, and `ai-web`.
- Persist the selection in `.linktools/config.yaml` as `model_api: anthropic`, alongside `model: your-model`. `MODEL_API` / the existing `LINKTOOLS_MODEL_API` configuration can also select the protocol; an explicit CLI option wins.
- `--base-url`, `--api-key`, and `--model` are one-shot overrides. With Anthropic Messages, the corresponding configuration/environment fields are `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, and `ANTHROPIC_MODEL`; both OpenAI protocols use the existing `OPENAI_*` fields. The selected protocol's existing LinkTools config resolver still supports `LINKTOOLS_`-prefixed configuration and its non-secret cache. Anthropic never falls back to OpenAI credentials or endpoints.
- Model selection order is explicit nonempty CLI value, selected-protocol LinkTools configuration, workspace `model`, then the selected-protocol native fallback. Standard LinkTools configuration itself reads both native and `LINKTOOLS_`-prefixed environment variables. Connection settings use explicit CLI value, selected-protocol LinkTools configuration, then the native fallback. Empty connection values retain the native SDK fallback to the selected protocol's environment; they do not disable environment credentials. Credentials are secret fields and are not persisted by configuration resolution.
- Install `linktools-ai[anthropic]` for Anthropic Messages, or `linktools-ai[openai]` for either OpenAI API; add `web` for `ai-web`, for example `linktools-ai[anthropic,web]`. Missing provider extras produce an installation hint before a Runtime is opened.
- Endpoint paths retain native SDK semantics: OpenAI normally uses a base ending in `/v1`; Anthropic normally uses the server root and appends `/v1/messages` itself. Configure a gateway according to its supported API, not by copying an OpenAI endpoint.
- Arbitrary `model_settings` JSON is a Python binding option, not a CLI option. It accepts SDK common/provider settings and nested `extra_body` for endpoint request fields; thinking translation uses the SDK directly, independently of whether a response contains thinking parts.
- Generic limits use `--context-window`, `--max-tokens`, `--timeout`, `--max-retries`, `--retry-delay`, `--retry-max-delay`, and `--retry-backoff-factor`. Workspace keys use the same words with underscores; environment configuration uses `LINKTOOLS_MODEL_CONTEXT_WINDOW`, etc. Context/output limits are tokens; timeout/delays are seconds. Explicit CLI values override LinkTools configuration/environment, then workspace values, then library defaults. See the [model configuration guide](docs/model-protocols.md#generic-limits-and-configuration-names).
- `--planning` enables planning for the execution.
- `--thinking` requests model thinking when supported.
- `--json` emits one terminal JSON result.

### Model configuration sources

The CLI retains the standard `ConfigField` resolution path. Protocol-specific fields
are selected after resolving the API, so configuring Anthropic does not require
passing connection options on every invocation:

```bash
export LINKTOOLS_MODEL_API=anthropic
export LINKTOOLS_ANTHROPIC_MODEL=claude-sonnet-4-5
export LINKTOOLS_ANTHROPIC_BASE_URL=https://api.anthropic.com
# Supply LINKTOOLS_ANTHROPIC_API_KEY through your environment/secret manager.
ai-run "review this change"
```

For either OpenAI API, use `OPENAI_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`
with the same `LINKTOOLS_` prefix, and select `openai` or `openai-responses`.
Unprefixed native variables are also accepted by the standard config resolver. API selection is a
protocol choice, not a provider-name or model-name guess.

The standard project profile is `.linktools.json` in the process working directory;
the user profile is `~/.linktools/linktools.json`. For example:

```json
{
  "config": {
    "MODEL_API": "anthropic",
    "ANTHROPIC_MODEL": "claude-sonnet-4-5",
    "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
  }
}
```

These files are distinct from the workspace's `.linktools/config.yaml`.
`--project` selects the workspace; it does not relocate the process's standard
profile. The local profile overrides the user profile. Inside standard config,
profile `config` fields take precedence over profile `env` fields and process
environment variables, followed by runtime overrides and persisted config. Within
an environment layer, an unprefixed field takes precedence over its `LINKTOOLS_`
form when both are set.
The CLI uses that existing precedence unchanged; explicit CLI model/connection
values override it for one invocation. Workspace `model` and native environment
fallbacks apply only when higher-priority values are absent, as described above.

Both protocols use `secret=True` for their API-key field. Reading configuration
or passing a CLI override does not save keys to the configuration cache or print
keys in web status. A key deliberately placed in a profile remains plaintext in
that user-authored file; prefer environment injection and never commit it. Existing
non-secret configuration cache values remain readable and are not overwritten by
CLI arguments.

### Local Web console

```bash
python manage.py install --editable 'linktools-ai[web]'
ai-web --project /workspace/project --model your-model
```

Open `http://127.0.0.1:8765` for conversations, live execution, history,
model/tool details, metrics and Runtime status. The command surface is
`ai-run`, `ai-acp`, and `ai-web` (also `lt ai run`, `lt ai acp`, and `lt ai web`).
The former history, session, status, trace and metrics commands are consolidated
into the Web console; their old entry points are removed without aliases.
See the [Web console guide](docs/web-console.md) for command coverage, local
security, persisted history and explicit recovery of stopped executors.

### Python

```python
from linktools.ai import RuntimeFeatures, Runtime, Workspace
from linktools.ai.capability import FileSystemCapability
from linktools.ai.capability import MemoryCapability, ShellCapability
from linktools.ai.model import create_model_binding
from linktools.ai.persistence import PersistenceStorage

workspace = Workspace.initialize("/workspace/project")
binding = create_model_binding(api="openai", model="gpt-4o-mini")
storage = PersistenceStorage.in_memory()
features = RuntimeFeatures("workspace")
features.model("default", binding)
features.capability(FileSystemCapability(workspace))
features.capability(ShellCapability())
features.capability(MemoryCapability())

async with Runtime.open("default", storage=storage,
    features=features,
) as runtime:
    result = (await runtime.agents.get("default").run(
        "review this change",
        planning=True,
    )).result
```

Memory is selected once through `MemoryCapability(scope="default")` in Runtime features,
not through Agent, Session or Task invocation arguments. Its `read_memory`, `search_memory`,
`write_memory` and `delete_memory` tools join the same Agent candidates as other capability
tools. The default `allow_tools=("*",)` exposes them automatically; an explicit selection
such as `allow_tools=("read_memory",)` restricts them, and `allow_tools=()` exposes none.
Omitting the declaration disables memory for ordinary SDK executions; local CLI commands
register the default declaration. Memory content is read and changed through these tools,
not automatically injected into every model request.
Admitted executions retain their scope across recovery, while imported input contexts
use isolated captured memory. Task inputs do not configure memory; new executions use
the Runtime declaration, while recovery retains the execution's admitted scope.

A Task-bound execution retains its result until the Task node is durably settled,
not merely until an observer finishes or shuts down. Recovery must reacquire the hold
before consuming its existing execution result; it cannot reopen closed retention or
rerun the Agent to replace a missing result. Terminal graph access through wait,
recovery or cancellation also completes any outstanding hold release; this is not a
background garbage-collection guarantee for graphs that are never accessed again.

`Runtime.open()` is the public composition root. The Runtime composition is immutable for the lifetime of the context; registrations are completed before it opens.

Include the `Runtime` and `PersistenceStorage` imports in startup measurement.
Include import and `Runtime.open()` initialization in the caller or deployment's
startup budget, and report readiness only after the context opens successfully.
`Runtime.open()` imposes no fixed startup deadline. Reuse the opened Runtime for
its service lifetime; execution deadlines do not replace a startup budget.

A feature loader reads model configuration for each agent run. Its resolved
binding is reused within that run; the next run reads updated configuration.
To give multiple routes the same static binding, register that object under each name:

```python
binding = create_model_binding(
    api="openai", model="gpt-4o-mini",
    api_key=get_api_key(),
)
features.model("production", binding)
features.model("default", binding)
```

### Protocols, native request fields and thinking

Install `linktools-ai[openai]` for Chat Completions and Responses, or
`linktools-ai[anthropic]` for Messages; combine extras when using both.
The base package does not install either provider SDK.

`create_model_binding(api="anthropic", model="claude-sonnet-4-5")` returns a
model binding without a route name. Protocols are `openai` (Chat Completions),
`openai-responses`, and `anthropic`. Register bindings in the same feature
container as tools and capabilities:

```python
from linktools.ai.model import create_model_binding
from linktools.ai.runtime import RuntimeFeatures

features = RuntimeFeatures()
features.model("assistant", create_model_binding(api="anthropic", model="claude-sonnet-4-5"))
# Or load one fresh binding for each agent run. The function is synchronous.
features.model("deferred", lambda: create_model_binding(api="openai", model="gpt-4o"))
```

Runtime captures the route mapping at opening without evaluating every loader.
A callable is evaluated once per agent run. That run uses the same binding for
contract capture, model validation, tool rounds and retries; the next run reloads
it. Concurrent runs do not share mutable loader results. Client resources are
created and released per run. See [model protocols](docs/model-protocols.md) for
custom bindings, request-body extensions, restore boundaries and trace semantics.

`create_model_binding(..., model_settings={"extra_body": {"enable_thinking": True}})`
forwards native body fields when the endpoint supports them. Common and
provider-specific SDK settings go directly in `model_settings`; unknown keys are
not automatically body fields. A host can pass its JSON/YAML mapping without a
custom `ModelBinding`. Output limits and timeouts belong in `model_settings`, not
in duplicate factory arguments. An explicit SDK setting and `extra_body` cannot
both own the same request object, including token limits; conflicts fail before
sending rather than silently overriding or deep-merging values. Keep credentials
in connection configuration, not contract-captured semantic values. Operational
`timeout`, `request_timeout`, `max_retries` and `extra_headers` are excluded from
the semantic contract.

Transport retries belong only to `create_model_binding(max_retries=...)`; native SDK
retries stay disabled. Omit `model_settings["max_retries"]`; its only accepted
explicit value is integer `0`, which does **not** disable LinkTools retries.
Use `create_model_binding(..., max_retries=0)` for no transport retries. The default `2`
permits up to three attempts on a retryable failure, including when an old settings
mapping contains `"max_retries": 0`; migrate that intent to the factory argument.
See [transport retry semantics](docs/model-protocols.md#transport-retries).

Agent/run `thinking=` supports `"max"`. The default `None` inherits settings/native
capabilities; an explicit host effort takes precedence over application Thinking.
`False` explicitly requests the least thinking available on always-on models.
SDK provider/body precedence remains unchanged. CLI omission inherits; use
`--thinking` or `--no-thinking` for an explicit choice.
The pre-release `profile=` and `model_thinking_control` APIs are removed; see the
[migration guide](docs/model-protocols.md#native-thinking-and-migration).

## 2. Define application capabilities and Agents

Use `RuntimeFeatures` for direct application registrations:

```python
from linktools.ai import AgentContext, RuntimeFeatures, Runtime
from linktools.ai.capability import FileSystemCapability
from linktools.ai.capability import ShellCapability

application = RuntimeFeatures[None]("application")
application.model("default", binding)
application.capability(FileSystemCapability(workspace))
application.capability(ShellCapability())

@application.tool
def lookup_ticket(ctx: AgentContext[None], ticket_id: str) -> str:
    return ticket_id

application.agent(
    "audit",
    model="default",
    instructions="Review the supplied evidence carefully.",
    allow_tools=("lookup_ticket",),
    allow_skills=("review",),
    allow_subagents=(),
)

async with Runtime.open("default", storage=storage,
    features=application,
) as runtime:
    result = (await runtime.agents.get("audit").run("inspect ticket SEC-123")).result
```

Ordinary tools receive an invocation-local `ctx.tool_call` identity; native SDK hooks
use `ToolCallIdentity.from_context(ctx)`. Both use `TraceCapability.for_context(ctx)`
for explicit source-confirmed Trace publication when enabled. See
[tool invocation identity and Trace visibility](docs/tool-invocation.md) for batching,
authorization and recovery boundaries.

Named behavior identity is exactly `(kind, id, revision)`. Agent, Tool, Skill, MCP, Capability, Task, and TaskExpander do not maintain a second hash/digest identity. Admitted native hooks and managed calls retain these references; Runtime resolves the matching current implementation without a second provider registry. Agent contracts, effect records and Asset version references retain their own execution, authorization and byte-integrity facts. Tool, Skill, MCP and generic Capability identity checks use only their ID and revision within the kind namespace; configuration equality is the caller’s responsibility, not a second identity check. Agent/Task declaration validation and resource access, sandbox policy and output validation remain separate boundaries. `RuntimeFeatures.tool()` and `RuntimeFeatures.capability()` default to revision `1`; Agent/Skill/MCP declarations also carry revision `1` unless explicitly changed. Generic Pydantic capabilities retain their native Pydantic AI behavior, and LinkTools revalidates final output against the durable `OutputBinding`.

Generic capabilities are trusted host-Python extensions. LinkTools preserves their native hooks and does not sandbox or deny their file, network, or process access; only LinkTools-owned workspace, opaque-effect, and deferred-resolution boundaries provide those controls.

LinkTools-owned Tool declarations carry their runtime metadata in
`ToolDefinition.metadata`. `RuntimeFeatures.tool()` writes the registered
`effect_policy`, `plan_safe`, and `tool_class=business` values there; Workspace
and MCP owners declare their own effect policy, class, path, and context
metadata. Plan filtering, sandbox selection, leaf effect handling, and compaction consume
these declarations instead of inferring behavior from Tool names.

`RuntimeFeatures.agent()` creates an `AgentSpec`; the declaration carries its explicit positive `revision` in the single v1 wire contract.

### Native SDK composition and Runtime hosting

`SkillCapability`, `SubagentCapability`, and the capabilities returned by
`filesystem_capabilities(..., backend=...)` can be composed directly with a native
Pydantic Agent. Supply their public source registry, delegate, or already-opened
workspace backend, and install the public SDK feedback adapter once:

```python
from pydantic_ai import Agent
from linktools.ai.capability import (
    PydanticToolControlCapability, SkillCapability,
)

agent = Agent(
    model,
    capabilities=[PydanticToolControlCapability(), SkillCapability(skills, sources)],
)
result = await agent.run("Use an available skill.", deps=agent_context)
```

`agent_context` is an `AgentContext` populated by the caller with its application
dependencies and authorized identity. It is not a Runtime service locator or
proof of authorization. The adapter converts `ToolCallRetry` and `ToolCallFailed`
into the SDK's model-facing feedback, preserving its retry budget. Unrelated
errors, native SDK controls, and cancellation are not translated. Runtime already
installs this same adapter; Runtime users do not register it again. Its public
`build_model_retry()` and `build_tool_failed()` class methods also serve deferred
recovery, so normal execution and recovery share one conversion owner.

Native files and commands share one explicitly owned environment:

```python
from pydantic_ai import Agent
from linktools.ai.capability import ShellCapability
from linktools.ai.capability import FileSystemCapability, PydanticToolControlCapability
from linktools.ai.workspace import LocalWorkspaceBackend, Workspace

project = Workspace.load("./project")
backend = LocalWorkspaceBackend(project.root)  # Trusted host execution; no OS isolation.
try:
    files = FileSystemCapability(project).for_backend(("read_file",), backend=backend)
    shell = ShellCapability.for_backend(("run_command",), backend=backend, policy=project.policy.tool_permissions)
    agent = Agent(model, capabilities=[PydanticToolControlCapability(), files, shell])
    result = await agent.run("Inspect the project.", workspace=backend)
finally:
    await backend.close()
```

`ShellCapability` owns the four command tool schemas and policy metadata; the
single workspace provider owns its command processes and cleanup. Native
Pydantic AI Workspace remains the execution API, without a separate shell
workspace or adapter lifecycle.

Native SDK composition does not create Runtime admission, approvals, effect
journals, receipts, checkpoints, or recovery. Native capabilities may also be
registered with `features.capability(native_capability, revision=1, scope="agent")`;
their SDK lifecycle remains native. Selecting a capability does not individually
filter its internal toolset through `allow_tools`. Tools requiring Runtime's
managed guarantees must use the existing tool, MCP, or Workspace declaration
paths rather than assuming an arbitrary native toolset is managed automatically.

Capability names do not imply one execution mode. `AssetCapability` is consumed
during source resolution, not native execution hooks. Session, Execution,
Checkpoint, Trace, and ToolResponses capabilities configure Runtime services.
Unbound host declarations do not supply those services to a native Agent: pure
source/configuration declarations are rejected rather than silently ignored;
Execution, Checkpoint, and Trace require their public service bindings.

Use each existing `CapabilityContribution` to materialize independent native
result/input behavior. Bare `ToolResultsCapability` and `ReferencedInputsCapability`
are callback contracts, not automatic SDK execution boundaries. The model is
supplied separately, never to a capability:

```python
from linktools.ai.capability import CapabilityContribution

projection = CapabilityContribution.from_opaque(
    "capability", "projection", projector, revision=1,
)
inputs = CapabilityContribution.from_opaque(
    "capability", "documents", authorized_inputs, revision=2,
)
agent = Agent(
    model=model_binding.materialize(),
    capabilities=[
        PydanticToolControlCapability(),
        projection.materialize_capability(),
        inputs.materialize_capability(),
        SkillCapability(skills, sources),
    ],
)
```

`materialize_capability()` accepts Agent-scoped capability declarations, not
Tool/Agent/Skill/MCP authoring declarations or Runtime-scoped configuration.
References use the exact `CapabilityRef("capability", "documents", 2)` above.
The SDK alone owns composition, activation, `for_run`, and cleanup. Tool results
are projected once after a raw success, before native success observers; an error
recovered by an SDK hook is not a raw success. Projection failure is not permission
to repeat an already-completed tool. Runtime reuses these callbacks at its original
pre-receipt boundary and does not install a second native projection path.

Referenced input is loaded only into an ephemeral provider view. History keeps
the descriptor and summary, while provider errors and retained attempt errors
omit input bodies. Built-in `ModelBinding.materialize()` models carry their input
contract. A custom materialized model must supply the public `ModelInputValidator`
contract; the open `ModelBinding` protocol alone does not prove input permission.
An unknown actual model or an unsupported native fallback composition fails before
loading or provider IO when references are present. Ordinary capabilities without
references remain usable with ordinary native models. Model overrides do not borrow
the previous model's permissions. Explicit `ReferencedInputsCapability.load()`
remains available for authorized reads and integrity checks.

A bound Workspace enforces its own `WorkspacePolicy` for native tool calls.
`ask` uses the SDK's `DeferredToolRequests` / `DeferredToolResults` approval flow;
callers must include deferred requests in the Agent output type when needed.
`deny` rejects before a sandbox operation and does not affect unrelated business
tools. A custom `wrap_toolset` takes responsibility for the complete execution
boundary, including authorization; Runtime supplies its admitted boundary there
instead of applying both native and Runtime policy paths. Workspace policy does
not turn an unrelated native MCP transport into an OS sandbox or authorize all
other file-reading tools.

The creator retains resource ownership. Public standalone adapters borrow their
sources, delegates, and workspace backends; they do not close those dependencies.
Runtime drains its own work and closes its owned services without taking ownership
of application clients. A reference loader cleans up temporary resources it creates
on success, failure, and cancellation. Neither mode duplicates the SDK's
`for_agent`/`for_run`, ordering, activation, or run-local cleanup lifecycle.

### Tool results before persistence

Use an Agent-scoped `ToolResultsCapability` to project successful tool results
before Runtime stores an external-effect receipt. The same hook covers
ordinary Python tools, Workspace tools such as `read_file`, and MCP tools:

```python
from collections.abc import Mapping
from pydantic_ai.tools import ToolDefinition
from linktools.ai.capability import (
    AgentContext, ToolResultsCapability, TOOL_MCP_SELECTOR_METADATA_KEY,
)

class ApplicationResults(ToolResultsCapability):
    async def process_tool_result(
        self, context: AgentContext[object], tool: ToolDefinition,
        arguments: Mapping[str, object], result: object,
    ) -> object:
        selector = (tool.metadata or {}).get(TOOL_MCP_SELECTOR_METADATA_KEY, tool.name)
        # Route explicitly supported results using selector and the admitted
        # context. Return result unchanged for all other tools.
        return result

features.capability(ApplicationResults(), id="application.results", revision=1, scope="agent")
```

For MCP, Runtime sets the metadata selector from the actual server binding and
upstream tool name; server-supplied metadata cannot override it. The selector
uses the existing `mcp_tool_selector(server_id, tool_name)` format. Other tools
use their model-visible `tool.name`. The context preserves the execution's
admitted principal. Arguments are a read-only top-level mapping of the existing
validated Python values, not another JSON conversion or authorization boundary;
processors must not mutate nested borrowed values or the tool definition.

Runtime first authorizes and invokes the tool, then applies selected result
capabilities in their captured capability/container order. Only the final
projection reaches the existing operation owner. Effect-free tools also run
the hook once but acquire no operation journal. Native SDK
`after_tool_execute` still runs once afterward; it does not retroactively
change an already stored operation receipt. Completed-operation replay and
offline response fixtures already supply final results and skip these hooks.

The default implementation preserves the result. An application can explicitly
return `ToolReturn(return_value=summary, content=[referenced_content])` for
reconstructible text or binary content instead of persisting its body. Its selected
`ReferencedInputsCapability` must independently authorize and rebuild the
exact immutable content on consumption and recovery. A summary or temporary
path alone cannot restore bytes. Keep necessary receipts and non-reconstructible
results; this is not automatic lossy summarization of every tool result.

To customize the placeholder for one file occurrence, pass the list returned by
`with_presentation` directly as tool content. Do not wrap the list again:

```python
return ToolReturn(
    return_value={"page": 1},
    content=referenced_content.with_presentation(
        summary="[Image: page 1]",
        companion_text=["OCR from page 1, available alongside the image."],
        group=evidence_id,
    ),
)
```

For Session input, pass the same flat list as input content. The summary is used
in later model requests after the file has been consumed. Companion text
retires with that occurrence; unrelated text and the original recorded result
are unchanged.

Use `retire_on="group_completion"` with a `group` on tool-delivered media
only when the model needs the file in later requests before a business step
finishes. The default is `"consumed"` and does not resend consumed media.
Waiting for group completion can send the attachment again before completion.

In `ToolResultsCapability.process_tool_result`, mark the group complete after
checking the authoritative business result:

```python
if tool.name == "save_analysis" and result["saved"]:
    return ctx.attachments.complete_group(evidence_id, result=result)
return result
```

After this successful tool receipt commits, the next new request replaces
earlier opted-in media and its companion text with the supplied summaries.
The same tool batch's new attachments and the original Session/Trace
transcript stay intact. Later executions resume normal consumption-based
retirement. The group is an execution-local host key, not an authorization
grant or a model argument. `ctx.attachments.recent_references` offers up to
two reusable references without loading their bytes; completed earlier
members no longer appear there.

Use `ReferencedContent(..., representation="text")` for content that should
reach the model as an ordinary string, without attachment-profile permission.
The loader still returns the exact version's bytes; Runtime verifies their
size and digest before strict UTF-8 decoding. MIME remains descriptive metadata
(for example, `application/json` or `text/csv`), not a representation selector.
The default `representation="binary"` retains existing file-input MIME
admission and SDK encoding, including for `text/plain` documents. Invalid UTF-8
fails before provider dispatch; bytes are never silently replaced or repaired.
Both representations keep the existing input-size limits and transient-content
lifecycle: only descriptors/consumption summaries are retained, not loaded bodies.

Several selected `ReferencedInputsCapability` contributions may serve different
source references. Runtime routes each descriptor only to its exact selected
`CapabilityRef`, retaining the original actor and saved revision. Missing sources
fail before any loader runs; a single contribution containing multiple loaders
is ambiguous and is rejected. There is no fallback to a different source or a
second loader registry. Reopened hosts must still supply the saved capabilities
and immutable resource versions.

Optional `source_parameters={...}` retains source-owned JSON reconstruction
arguments with a reference. Values are detached and deeply immutable; they do
not enter the displayed model summary or define capability identity. Keep only
necessary parameters, never content bodies or credentials. The selected loader
must still authorize the original actor and exact parent/version; parameters
are not authorization proof. Keep `AssetKey.id` short and opaque instead of
encoding a complete reconstruction request into it.

File-result projection preserves existing `files` receipts by copying each bound
binary's `identifier` to its replacement reference. Runtime supplies the original
occurrences before processing and validates their identifiers, MIME, size and
digest afterwards. Equal content alone never identifies a file occurrence.
The optional reference `identifier` is not source identity or authorization;
ordinary text references need no file occurrence.

The local context heuristic accounts for pending text references using their
UTF-8 byte size, approximately four bytes per token, rather than only their
small descriptor. This is an estimate without loading content; actual provider
usage and explicit provider token counting remain authoritative.

Result and input callbacks borrow the effective instances returned by native
SDK `for_run`, including initialization and cleanup on those same instances.
Runtime does not bind or close them again. Result dispatch follows native
capability ordering and activation, with isolated scopes for concurrent calls.

Result capabilities use normal capability `id + revision` capture and recovery,
including Asset-loader contributions. Reopened hosts supply the implementation
for the saved revision; callers own same-revision consistency and bump the
revision when changing behavior. There is no callback digest or second result
store. A processing error or cancellation after a tool returned cannot establish
that an external effect is safe to repeat: existing unknown-effect recovery
rules remain intact. Original tool errors, permissions and effect policies are
unchanged.

## 3. Workspace and declaration assets

Registering `FileSystemCapability(workspace)` at Runtime scope contributes the stable
ten file tools, including bounded reads and attachments. Register native
`ShellCapability()` separately for command tools. Neither
capability discovers Agent, Skill, or
MCP declarations from Workspace paths.

Agent, Skill, MCP, and repository rule files use one explicit source: register
`AssetCapability(store)` with `features.capability(...)`. Passing the raw
`RuntimeFeatures` declaration transfers the store's lifecycle to Runtime, which
initializes it and closes it after all producers stop. A declaration and its
store belong to one Runtime lifetime; wrapping the same store in another
declaration does not create an independent resource. An already initialized
store still transfers ownership when passed this way.

`runtime.features` exposes a `RuntimeFeaturesSource`. Inspect the current
composition with `await runtime.features.resolve()`. To share a source across
Runtimes, its external owner initializes the store, passes `features.borrow()`
to each Runtime, keeps the store open until every borrower finishes, and closes
it in `finally`. Borrowing does not freeze registrations, loader slots or Assets.

```python
from linktools.ai.capability import AssetCapability
from linktools.ai.runtime import Runtime, RuntimeFeatures

features = RuntimeFeatures("application")
features.capability(AssetCapability(store))
async with Runtime.open("application", storage=storage, features=features) as runtime:
    current = await runtime.features.resolve()
    # Inspect current.contributions and use Runtime inside the same lifetime.
```

For externally owned Assets:

```python
try:
    await store.initialize()
    features = RuntimeFeatures("application")
    features.capability(AssetCapability(store))
    source = features.borrow()
    async with Runtime.open("application", storage=storage, features=source) as runtime:
        current = await source.resolve()
finally:
    await store.close()
```

Every new run resolves complete declarations and native hooks. Business tools,
MCP and Skills also resolve current candidates at each model step and call.
Selectors and the capability filter apply at those boundaries. `("*",)` permits
new names, explicit Skill IDs can name Skills added later, and `()` disables
Skill tools. Replacing any loader slot affects the next resolution. Conflicting
identities or layouts fail closed. Omitting `AssetCapability` contributes no
Asset declarations.

Every Asset kind uses `AssetVersionRef` for byte-version reads through
`AssetStore.resolve_versions()` and `read_versions()`. Each resolution retains
the references it actually reads; a source revision change does not invalidate
later resolution. Writable backends retain historical versions.
`DirectoryAssetBackend` is a read-only view of local files and ignores the
requested revision by default. `AssetStore` still verifies the current bytes
against each selected size and digest, so changed or missing bytes cannot
satisfy an old version read. Declaration format versions, named revisions and
Asset byte versions remain separate.

Persistent versioned assets use SQL metadata, including local SQLite, with
optional ObjectStore-backed content. See [Asset storage](docs/asset-storage.md)
for provisioning, directory-reader semantics and the versioned filesystem
backend replacement boundary.

Repository rules use the `rule` Asset kind and Markdown keys such as
`AssetKey("rule", "review.md")` or `AssetKey("rule", "python/strict.md")`.
Rule Markdown is an instruction document at root scope; its content is not
reinterpreted as Workspace configuration. Resolved Rule instructions work with
or without a Workspace. When a Workspace exists, `AGENTS.md` is additionally
resolved from the Workspace directory. The Workspace's `.linktools/rules`
directory is not an implicit rule source. A directory-backed AssetStore can
expose local rule files through `DirectoryAssetBackend` and a
`PrefixAssetPathAdapter`. Accepted contexts use verified retained Rule Asset
references where available; see [Rule instruction storage and recovery](docs/original-execution-input.md#retained-rule-instructions).

For downstream declaration formats or custom kinds such as `worker` or
`audit`, implement `CapabilityLoader` and register it for its input Asset
kind with `assets.loader("audit", loader)`. One kind has exactly one loader;
registering `agent`, `skill`, `mcp`, or `rule` replaces that built-in
parser slot instead of chaining with it. Every loader receives the same
`CapabilityLoadContext`: `read()` / `read_many()` read this resolution's
immutable versions, while `bind_versions()` returns their `AssetVersionRef`
values for execution-bound resources. Loaders return normal
`CapabilityContribution` values, or `RepositoryInstructionDocument` for
instruction-only inputs such as Rule. Use
`CapabilityContribution.from_declaration(...)` for Agent, Skill, and MCP
declarations. Resource-backed declarations remain owned by the same
AssetCapability AssetStore; a custom loader may change declaration format or
layout but does not implement a second version store. No additional
Registry/Provider abstraction is required.

The built-in file layouts are deliberately small: Agents use
`<id>/AGENT.md`, Skills use `<id>/SKILL.md` or `<id>/skill.md`, and MCP servers
use `<id>/mcp.json` or `<id>/mcp.yaml` for every supported transport. Flat Agent/Skill/MCP declaration
files are not a second built-in authoring path. Authoring adapters validate the fields they consume without rejecting unrelated
ordinary fields. `AgentSpecAdapter`, `SkillSpecAdapter`, and
`MCPServerSpecAdapter` convert supported authoring inputs into their matching
Spec values, while the corresponding `*SpecCodec` classes own durable
serialization and contract projections. Custom source kinds such as `worker`
can use `AgentDeclarationLoader("worker", defaults=...)`; explicit Agent
fields still override validated defaults.

Captured resource paths must also be portable: use relative POSIX paths with
filenames valid on Windows as well as Unix. Colons, Windows reserved names,
and trailing dots or spaces are rejected consistently during capture and
materialization, including for in-memory assets.

Skill filenames accept the two spellings supported by the Agent Skills
[reference parser](https://github.com/agentskills/agentskills/blob/69ef37e9424c0a7ea9dd2293b559e43ec8176379/skills-ref/src/skills_ref/parser.py).
Use `SKILL.md` for portability: other clients may require that exact spelling.
Both files in one package are rejected as conflicting declarations, just like
multiple MCP declarations; LinkTools does not silently prefer one. Other
declaration filenames, package IDs, resource paths, and field names retain
their existing case-sensitive matching.

`AGENT.md` and `SKILL.md` may include a `metadata` map. Skill metadata is
not shown to the model. The optional `metadata.linktools-revision` value may
be a positive integer or its decimal string representation and maps only to
the named Skill revision. The `name` in `SKILL.md` is the package-local
authoring name; the model uses the full Skill ID from `list_skills` or the
preload heading. Model-facing root instructions do not repeat the local
name, a frontmatter `id`, or the catalog description. Other Agent Skills fields, including
`allowed-tools`, remain author content and do not grant Runtime permissions.
Request hooks must preserve named preload instruction parts on new requests.
A native continuation can reuse an already recorded preload when replaying
the same instruction prefix; matching text in another instruction does not
create a preload receipt.

Shared MCP configuration uses the common `mcpServers` JSON shape through
`MCPServerSpecAdapter.decode_config(data, revision=...)`. LinkTools does not
auto-discover a project `.mcp.json` or treat arbitrary flat MCP JSON Assets as
shared configuration. The host or a custom `CapabilityLoader` explicitly
chooses the source and revision, then registers each resulting
`MCPServerSpec` with `RuntimeFeatures.mcp(server)` (or returns it from a
loader) into the same `RuntimeFeatures.resolve()` path.
Supported transports are stdio, Streamable HTTP (`http` and
`streamable-http` authoring names), and explicit legacy `sse`; LinkTools
does not fall back from one remote transport to another.

`RuntimeFeatures.resolve()` returns a `RuntimeFeaturesResolution` for one
inspection: group id, contributions, Rule instructions, source revision,
Workspace association, model routes and a read-only Asset reader. It is not an
input to `Runtime.open()`. Pass the original declaration
for Runtime-owned Assets or `features.borrow()` for externally owned Assets.
A later call reads current registrations, loader slots and Asset declarations.
Registering the same kind and id replaces that direct registration. Independent
sources that produce conflicting identities still fail closed.
The old resolution can still read its retained versions where the backend
supports them; it cannot freeze or invalidate the live source.

Directory-backed Skill packages retain a native absolute package path when
all effective Skill assets under the declared resource root map to one
consistent local package tree. The declaration filename is loader-defined; it
does not need to be `SKILL.md`. This allows Skill scripts to be invoked by
absolute path without letting a single file symlink redefine the package root.
If an overlay mixes resource origins, the declaration view is virtual rather
than claiming a single native package directory. LocalWorkspaceBackend requires
one matching native tree.
New Skill reads resolve current definitions and resource references. A tool result already retained in Conversation/checkpoint history keeps its original content; an uncommitted or new read may observe current content. Skill reads do not introduce a separate durable receipt or promise recovery without the configured persistence guarantees.
The workspace provider exposes existing local resource files by path after verifying their
bound Asset versions and executable bits. Resources without native file paths
remain available through `load_skill` but cannot be executed by file path.
Skill resource bytes are not copied to a temporary directory or Runtime ObjectStore.
Because the paths point to original files, external edits after verification can be observed by an already running process. A Skill or resource added during a run does not expand its prepared resources: `load_skill` returns an `asset:` location when no matching native path is available. Pass a listed relative resource path back to `load_skill`, not the location. Files already under the authorized Workspace remain usable through ordinary FileSystemCapability/Shell tools. The next run prepares its resources from the current allowed Skills.

For a stdio MCP package, the package directory supplies the default resource
root when `resource` is omitted; an explicit resource root takes precedence.
The resource root is also that server process's working directory, so a plain
argument such as `server.py` works together with sibling imports and relative
data-file reads. Native directory resources retain their verified local paths.
For Asset backends without native file paths, Runtime materializes the captured
Asset versions into a private temporary package tree for each run. The process
closes before that tree is removed on success, failure, or cancellation; runs
do not share a persistent resource cache. Materialization preserves the
configured host-stdio or workspace execution boundary and does not copy resource
bytes into Runtime ObjectStore. If process cleanup cannot establish safe
closure, resources remain available rather than being deleted under a live
process.

The existing `resource:<relative>` argument form is also supported. Capture
rejects absolute paths, traversal, and missing files in these references and
binds package files to Asset version references. A Streamable HTTP or SSE MCP
package has no resource root, and neighboring files are neither projected nor
uploaded. Outside a resource-backed stdio package, a string such as
`resource:literal` remains an ordinary argument.

MCP connection values are live declaration data rather than durable semantic
identity. The execution pin keeps the server id/revision, canonical transport,
semantic args, resource refs and execution policy, but excludes
`command`, remote `url`, `env`, `headers`, `init_timeout` and `read_timeout`. Recovery therefore requires
the host to supply the current declaration with the same MCP id/revision;
configuration values may change under that identity without a full-configuration
equality check. Callers own same-revision consistency. Stored resource references,
source authorization and the effective sandbox execution policy are still validated;
identity equality does not authorize access to different resources.

### MCP files, Python registration, and shared configuration

All three entry points produce the same `MCPServerSpec` and use the same
selection, effect tracking, metrics, and recovery boundaries. Registration and
capture do not connect to servers; only servers selected by an Agent connect.
Every loaded declaration must still be valid, including its environment
references, even if an Agent does not select it.

The CLI reads its explicitly configured AssetStore. Its standard MCP location is
`workspace.storage_root / "mcp" / "<id>" / "mcp.yaml"` (or `mcp.json`);
custom stores choose physical paths through their path adapter. It does not
scan home directories, other workspaces, or `.mcp.json` implicitly.

Streamable HTTP needs only a URL. Use environment references for credentials:

```yaml
# mcp/security/mcp.yaml
url: https://mcp.example.internal/mcp
headers:
  Authorization: "Bearer ${MCP_TOKEN}"
init_timeout: 10
read_timeout: 60
```

Legacy HTTP+SSE must be explicit; a URL ending in `/sse` does not select it:

```yaml
# mcp/legacy/mcp.yaml
transport: sse
url: https://legacy.example.internal/events
headers:
  Authorization: "Bearer ${LEGACY_MCP_TOKEN}"
```

A stdio package can use a plain filename with any supported AssetStore:

```yaml
# mcp/local/mcp.yaml; server.py and its dependencies are in the same package
command: python
args:
  - server.py
env:
  API_KEY: "${LOCAL_MCP_API_KEY}"
```

No explicit `resource` field, temporary-directory option, or `resource:` prefix
is needed for this package layout. `args: [resource:server.py]` remains valid.
Direct Python registration still needs an explicit Asset resource root when
its files belong to an AssetStore rather than the host working directory.

JSON/YAML with only `command` defaults to `stdio`; with only `url` it defaults
to `streamable-http`. `type: http` and `transport: http` are authoring aliases
for `streamable-http`. Supplying both `type` and `transport`, an unknown
transport, or incompatible connection fields fails validation. Remote
servers cannot carry stdio `command`, `args`, `env`, or `resource` values.
An explicit declaration ID must match its package or shared-config entry ID.

Direct registration does not need an AssetStore unless the declaration has
local resources. Python preserves the existing `transport="stdio"` default,
so specify the transport for remote servers:

```python
import os
from linktools.ai import RuntimeFeatures
from linktools.ai.spec import MCPServerSpec, mcp_server_selector

group = RuntimeFeatures("services")
server = group.mcp(MCPServerSpec(
    "security",
    transport="streamable-http",
    url="https://mcp.example.internal/mcp",
    headers={"Authorization": f"Bearer {os.environ['MCP_TOKEN']}"},
    init_timeout=10,
    read_timeout=60,
))
assert server.id == "security"
group.agent("reviewer", allow_tools=(mcp_server_selector("security"),))
# Pass features=group to Runtime.open(...).
```

Import a shared configuration explicitly, then register its declarations:

```python
from pathlib import Path
from linktools.ai import RuntimeFeatures
from linktools.ai.spec import MCPServerSpecAdapter

group = RuntimeFeatures("services")
servers = MCPServerSpecAdapter().decode_config(
    Path("services.json").read_bytes(), revision=1,
)
for server in servers:
    group.mcp(server)
```

```json
{
  "mcpServers": {
    "security": {
      "url": "https://mcp.example.internal/mcp",
      "headers": {"Authorization": "Bearer ${MCP_TOKEN}"}
    }
  }
}
```

Environment expansion belongs only to the authoring adapter and only to
`url`, header values, and environment values. `${NAME}` expands once; `$$`
escapes a literal dollar sign. Expansion is not recursive, ordinary `$NAME`
is literal, and shell/default-value expressions and `.env` discovery are not
supported. Missing variables or malformed references fail with
`OUTPUT_CONTRACT_INVALID` without exposing their values. IDs, revisions,
commands, arguments, keys, and resource paths are never expanded. Python
Specs and durable wire decoding preserve strings literally.

Environment expansion happens whenever the authoring loader resolves the MCP
configuration. The next current-source resolution can observe changed files or
credentials without restarting Runtime. Directly registered Python Specs keep
their literal values until the host replaces their declaration; they do not
reread environment variables themselves. Static headers are service credentials, not credentials
inherited from a Principal or incoming request. Wire declarations contain the
connection configuration, but Runtime binding/history does not copy resolved
credentials into durable MCP contracts. Source files and backups containing
literal secrets remain sensitive.

`init_timeout` and `read_timeout` are optional keyword-only connection values
in seconds. Each must be finite and positive; booleans are invalid. Omitted
or `None` values preserve FastMCP Client defaults. An explicit `init_timeout`
bounds the complete transport startup, including SSE endpoint negotiation;
`None` keeps the SDK's stage-specific defaults. `read_timeout` governs
upstream request waiting, not the total Agent or Task deadline. Legacy SSE
also applies an explicit value to its SSE read timeout. HTTPS keeps SDK
certificate verification. There is no automatic anonymous downgrade,
OAuth login/refresh, transport fallback, or custom TLS/proxy interface.

Each selected MCP gets an independent Client per run. Connections are not
shared across concurrent runs, Subagents, tenants, or Runtimes. The SDK owns
protocol negotiation and supported tool-list cache invalidation; LinkTools
keeps its own tool names, selection, and `non_replay_safe` effect policy.
A server's replay-safety hints do not grant permission to replay writes.

Expected connection, negotiation, and discovery failures become
`MCP_CONNECTION_FAILED`; final Client destruction failures become
`MCP_CLEANUP_FAILED`. Safe diagnostics identify the server, transport, phase,
and available HTTP status, without recording URLs, headers, response bodies,
or credentials. Existing typed sandbox errors and cancellation retain their
meaning. Cleanup attempts every owned connection and does not replace a
primary failure with a cleanup failure.

A disconnect, timeout, or cancellation after a tool begins can leave its
external result unknown. Existing ToolOperation recovery requires confirming
that result before resuming; closing a connection is not a remote rollback.
A durable confirmed result is reused even when later cleanup fails. Recovery
creates a new Client from the currently supplied same-ID/revision declaration;
network session IDs, SSE cursors, and Client objects are not persisted.

Changing an address or credential under the same ID/revision must still reach
the same logical service, data domain, and behavior. Callers must use a new ID
or revision when changing logical behavior; LinkTools does not infer a revision
change by comparing configuration dictionaries. Tenant access, resource isolation
and execution policy are enforced independently. Asset version references do not freeze
a remote server's implementation.
Resources/prompts APIs, OAuth, dynamic end-user credentials, mTLS, server
publishing, and arbitrary third-party configuration import are out of scope.

### Execution workspace

Custom FileSystemCapability and ShellCapability share one native `WorkspaceBackend`. Configure
`RuntimeFeatures(workspace_factory=LocalWorkspaceBackend)` or a callable accepting
`root` and keyword-only `resources`. The default is `LocalWorkspaceBackend`;
Factory construction must perform no I/O. Runtime owns each returned environment, so its backend must implement `SupportsClose`; cleanup support is checked before activation.
`workspace_factory=None` explicitly disables local execution and never falls back
to the host. A factory may be configured without a project Workspace for Skill
resources and MCP stdio.

Providers are constructed without I/O and initialize on their first operation.
Runtime owns one provider per execution and closes it after success, failure or
cancellation. Native Agent callers pass that same provider directly through
`agent.run(..., workspace=backend)` and own its `close()`. There is no separate
Sandbox/session/adapter lifecycle. LinkTools `Workspace` remains the project
configuration and instruction context, while native Pydantic AI Workspace owns
execution path and text helpers.

`LocalWorkspaceBackend` is trusted host execution, not OS isolation. Command and
stdio execution require the provider to run in a POSIX environment; commands use
`/bin/sh`. On Windows, supply that environment explicitly and run the provider
inside it. Native Windows Python and `cmd.exe` execution are not supported.
LinkTools does not install or select a POSIX environment automatically. Applications requiring OS isolation must provide it outside this
backend or supply an appropriate custom workspace backend. File-only backends
do not acquire command or stdio support implicitly. Restricted Local providers
reject stdio unless trusted host stdio is explicitly permitted.

ShellCapability exposes command jobs; the workspace provider owns their process state and teardown
must establish process-tree quiescence. Runtime does not offer those jobs as
cross-execution services. FileSystemCapability uses the provider's bounded read and
content-state operations rather than a command fallback or whole-file reads.

HTTP/SSE MCP remains in the Runtime process network, independently of local
workspace isolation. A remote-only Agent does not initialize a local workspace.
A mixed run keeps stdio in its configured `host-stdio` or `workspace-stdio`
boundary. Remote tools receive explicit arguments, never automatic access to
workspace roots or mounted resources. Skills retain explicit read-only resource
membership; resource-backed stdio starts in that resource's package directory.

For a read-only Runtime session, configure the supported backend with one
immutable policy. Rules are root-relative POSIX patterns; an empty rule set
denies reads, and resource rules are keyed by `WorkspaceResource.id`:

```python
from linktools.ai import RuntimeFeatures, Workspace
from linktools.ai.capability import FileSystemCapability
from linktools.ai.capability import ShellCapability
from functools import partial
from linktools.ai.workspace import LocalWorkspaceBackend, WorkspaceReadPolicy

readonly = WorkspaceReadPolicy(
    readable_paths=("src/**", "README.md"),
    resource_paths={"review": ("**",)},
)
workspace = Workspace.load("/workspace/project")
group = RuntimeFeatures(
    "workspace",
    workspace_factory=partial(LocalWorkspaceBackend, read_policy=readonly),
)
group.capability(FileSystemCapability(workspace))
group.capability(ShellCapability())
```

When a `WorkspaceResource` declares `files`, file operations expose only those
members permitted by the read policy, and directory listings expose only their
permitted ancestors. A simultaneous `source` locates that set; it does not grant
the neighboring files. A source-only resource still declares the directory.
This constrains workspace file APIs, not trusted Local host processes. Applications
needing additional resource files must declare them explicitly. Independent
Workspace-relative grants retain their own policy.

## 4. Agent selection and capability policy

New Agents should normally set only `instructions`. Keep `system_prompt`
when the Agent deliberately needs its system messages retained in conversation
history, and leave existing Agent definitions unchanged. For changing
application-owned instructions, consider Pydantic AI's
[`on_change="append"`](https://github.com/pydantic/pydantic-ai/blob/v2.78.0/docs/agent.md#appending-instruction-changes)
when supported and prefix reuse matters. This policy belongs to the dynamic
instruction declaration, not to `AgentSpec.instructions`.

`AgentSpec` contains declarative selection policy:

```python
from linktools.ai.spec import AgentSpec

spec = AgentSpec(
    id="audit",
    model="default",
    instructions=("Audit the supplied change.", "Cite concrete evidence."),
    allow_tools=("read_file", "mcp:security:*"),
    allow_skills=("review",),
    allow_subagents=("triage",),
    planning=True,
    thinking="high",
)
```

Selectors apply to current declarations at their lifecycle boundary: Agent hooks
and delegation targets at admission, business and MCP tools at each model step,
and Skills on list/load. Explicit names can become available later without
widening the allowed selectors. Invalid selectors and conflicting declarations
are rejected. Already-admitted hooks and calls retain their recorded
`kind/id/revision`; an unavailable revision is not replaced with a newer one.
MCP selectors use
`mcp:<encoded-server>:<encoded-tool>` or `mcp:<encoded-server>:*`; use
`mcp_server_selector()` and `mcp_tool_selector()` to encode logical ids and
upstream tool names. For example, `security/audit` and `scan:file` become
`mcp:security%2Faudit:scan%3Afile`. The `mcp__` prefix is reserved for
model-visible transport names and is not an authoring selector.

Model-visible control text is partitioned by lifecycle. Binding-static Agent instructions, an initial Skill catalog hint, and Workspace guidance form the most stable prefix. `list_skills` provides the current Skill catalog; updates do not rewrite the standing prompt. Execution-static capability guidance and the repository instructions already active when the Execution starts follow that prefix and remain fixed for that Execution. Repository sources first discovered later through declared workspace path fields are kept in one refreshable overlay; only that overlay changes when a new scope becomes effective. Provider adapters may serialize these instruction parts as `system`, `developer`, or another supported instruction channel, and the physical request may still carry the same fixed prefix on every model call so provider prompt caching can reuse it.

Sessions remember discovered repository instruction scopes, not instruction text.
Before a new Execution's first model request, its current cwd and remembered
scopes, plus canonical `files` and inline `WorkspaceFileInput` targets, are
resolved again. Workspace `AGENTS.md` changes replace earlier content,
and deleted documents contribute no instruction; a deleted scope remains known
so a later recreation is also resolved. Unseen scopes still require the existing
tool-boundary reconsideration before the tool runs. Remembering a scope grants
no file or tool permission. Resuming the same Execution instead retains its
pinned initial documents and durable overlay. Explicit captured input contexts
also retain their captured instruction set. Scope memory is owned by that
Session; independent Sessions and subagents do not write into it. A child keeps
its parent's initial pinned sources, adding only rules for its explicitly supplied
attachments; a child without attachments keeps the original inherited pin.
Asset-backed Rule documents resolve from the current RuntimeFeatures source for each new Execution; an admitted instruction frontier remains unchanged.
Discovery scopes are persisted before the execution barrier, including with
separate conversation storage. A failed barrier can leave a discovered scope
remembered, but cannot execute its tool or change that Execution's pinned text.
Document and UTF-8 rendered-byte limits apply to the complete deduplicated
initial-plus-overlay set, not separately to each discovery batch. Resolver
implementations own these limits through `RepositoryInstructionResolver.validate`.
Approval recovery reuses only the original call's frozen, model-observed
instruction frontier; a later sibling discovery still requires reconsideration.
An approval never bypasses path validation or newly discovered instructions.
Instruction synchronization reports failed-call feedback without consuming or
resetting the ordinary tool retry budget; ordinary argument/tool retries keep
their existing policy. The blocked tool does not execute, and the next model
request receives the updated instruction overlay. This feedback does not
override a valid final answer emitted in the same model response: that answer
may complete the Execution without another model request.


The fixed prefix is not appended as a new conversation message on each model call. Lazy Skill bodies/resources, Memory contents, the current-plan reminder, user input, tool and Subagent results, attachments, and retry/error feedback remain dynamic request or conversation context. Memory guidance is fixed only for an Execution that enables Memory; Memory contents stay pull-based through the Memory tools, so updates from another Execution are observed when the Agent reads/searches Memory again rather than being pushed into the standing prompt. Workspace instruction text describes stable usage constraints only; authorization and approval remain Runtime-enforced behavior. Recorded requests may therefore contain the same fixed instruction parts repeatedly without representing repeated historical messages.

`allow_tools` controls ordinary/external model-visible tools. `mode="plan"` selects plan mode for an execution; `planning` controls whether the Agent has the planning capability. Plan mode implies `planning=True`. Runtime infrastructure capabilities such as planning, memory, Skill loading, and Subagent delegation are composed by Runtime according to the resolved execution contract.

Named subagents are root Agent definitions selected from the current declaration source when their parent is admitted. A root Agent cannot select itself as a named subagent, and Runtime does not create a second registry for child Agents.

Use the tool exposed for the selected child:

- Without `input_schema`: `delegate_task(id="triage", task="Summarize the supplied notes.")`.
- With `input_schema`: use the dedicated tool, for example
  `delegate_task__summarize_document(task="Summarize the findings.", document_id="doc-42")`.
  Do not pass that child's ID to `delegate_task`. See the
  [AGENT.md input schema example](docs/subagent-progress.md#1-configure-named-recording-rules).

Use `list_subagents` if you need to discover the available children. If default
delegation is available, omit `id` from `delegate_task` to create a separate child
using the parent's admitted configuration, not its conversation history.
Role instructions belong in the Agent definition, not the tool arguments.
`files` is exposed only when the host enables file transfer on
`SubagentCapability`; it takes Workspace-relative paths, not references.
Tell the child about business references in the task or in a declared input field.

A subagent can [record committed tool results](docs/subagent-progress.md) with
host-registered rules selected by the Agent's `record` declaration. The
`return` condition selects which terminal outcomes include each field in
the parent's `data`. Execution status and failure codes remain unchanged;
only successful executions have formal `output`. Recovery replays committed
receipts without repeating the child or its tool effects.

## 5. Output contracts

The resolved output contract belongs to an execution, not to Session identity.
An Agent may declare a default JSON Schema through `AgentSpec.output_schema`,
`RuntimeFeatures.agent(..., output_schema=...)`, or the `output_schema` field in
its Asset declaration:

```python
from pydantic import BaseModel

class ReviewResult(BaseModel):
    approved: bool
    findings: list[str]

application.agent(
    "reviewer",
    model="decision-route",
    output_schema=ReviewResult.model_json_schema(),
    output_retries=2,
)
```

Root runs, delegated children, and Agent-backed Tasks use that same default.
Omitting `output`, or passing `output=None`, inherits the declaration; an Agent
without a declared schema produces text. An explicit run output type overrides
the default, and `output=AssistantTextOutput` from `linktools.ai.agent` explicitly
selects text even for a structured Agent. Task nodes can similarly override the
default with `output_type`.

The schema is validated through the existing `OutputBinding` structured-output
path, including native Pydantic AI correction retries controlled by
`output_retries`. Only JSON Schema constraints are declared; Python-only model
validators are not persisted. Each execution freezes the resolved output mode
and schema in its `AgentBindingContract`; recovery uses those stored values,
not a later Agent declaration.

An explicit per-run contract can be selected as follows:

```python
from pydantic import BaseModel

class Finding(BaseModel):
    title: str
    severity: str

agent = runtime.agents.get("audit")
result = (await agent.run(
    "inspect the patch",
    output=Finding,
)).result
```

The exact durable binding stores:

- the v1 `AgentSpec` contract;
- the resolved model configuration as diagnostic metadata (identity is the registered model ID);
- the admitted native hook references (`kind`, `id`, `revision`);
- selected Subagent ids and their direct execution bindings;
- `output_mode`;
- the canonical output JSON Schema;
- one `binding_digest`.

The binding contract does not persist Python output import paths or duplicate identity hashes. `ExecutionResult` exposes the derived `output_contract_digest` together with the terminal output.

## 6. Sessions and executions

Persistent SQL chat uses the same session and turn store with or without Step
checkpoints. With an explicit host authorization policy, use:

```python
principal = runtime.default_principal
await runtime.sessions.create_turn_session("chat-1", principal=principal)
turn = await runtime.sessions.start_turn(
    "chat-1", "inspect the first change", agent="audit",
    principal=principal, idempotency_key="first-change",
)
page = await runtime.history.turn_session("chat-1", principal=principal)
result = await turn.result()
```

Admission returns a Turn without waiting for completion. Use the handle to
read its result or invoke cancel/recovery; its ID is `turn.key.turn_id`. Agent selection belongs to each
turn, and application ownership belongs to the host's authorization policy.

### Non-SQL definition-bound sessions

Session metadata and a first turn are available through the default Session capability.
An unretained completed turn makes its Session context unavailable for later
resume or fork. For definition-bound sessions and independent execution forks,
configure retention before opening the Runtime:

```python
application = RuntimeFeatures(defaults={"execution": {"retain_history": True}})
# Open with Runtime.open(..., features=application) after registration.
```

```python
agent = runtime.agents.get("audit")
session = await agent.create_session("chat-1")

first = (await session.run("inspect the first change")).result
second = (await session.run(
    "return a structured summary",
    output=Finding,
    planning=True,
)).result

history = await session.history()
```

`Session.start/run/plan` and their Agent equivalents accept
`session_context="all"` (the default) or `"current_turn"` for session-bound
calls. `all` loads the committed continuation context, including any context
compaction already performed by native hooks. `current_turn` validates the
committed checkpoint metadata but does not load its old message bodies before
starting the new turn. The current user input, later model requests and tool
results within that turn remain intact. The selection is admitted with the
execution and participates in request idempotency; recovery reuses the accepted
context/checkpoint rather than discarding current-run messages again.

This is a model-context selection, not history deletion: retained session turns,
original user inputs and outputs remain available through History/timeline.
The selected turn becomes the next committed continuation, so a later `all`
continues that context; it does not resurrect earlier omitted messages. Use
History when the model needs an earlier authoritative answer. Selection does not
bypass Session authorization or make an unretained Session resumable. A
non-default selection requires a Session; independent executions use their
existing input-context contract.

A Session owns conversation continuity and the stable Agent id. Every new execution binds the current compiled Agent to that execution's output contract. Retry, fork, durable recovery, evaluation, and Task execution use the exact binding contract/digest required by their contract rather than re-running current selector discovery.

User prompt transport is also durable: plain text uses the `text` codec, while supported native Pydantic user content uses the v1 durable user-content codec. Unsupported external file lifecycle objects fail closed instead of being guessed or silently converted.

URL and uploaded-file content remains an external reference: Runtime persists
its declared metadata and does not implicitly download it. Inline binary
content and workspace file inputs are materialized as bytes before execution
reservation when their durable contract requires it. Model transport retries
use `max_retries=2` with `retry_delay=1.0` as the initial exponential backoff,
bounded jitter and provider Retry-After hints; see
[transport retry semantics](docs/model-protocols.md#transport-retries).
Agent `tool_retries` and `output_retries` default to `None`.
`RuntimeFeatures` supplies `3` for both unless configured otherwise; an explicit
Agent value, including `0`, wins. The compiler resolves retries before durable
binding, so recovery retains the admitted values across Runtime reconfiguration.

Model attachments use one string list, `input_types`, which defaults to empty.
Plain prompt text is unaffected; there is no `text` category. The built-in names
`image`, `audio`, `document`, and `video` expand to their corresponding Pydantic AI
MIME Literal values. Use a `mime:` prefix for an explicit MIME type or `type/*`
family. Attachments that do not match the resulting MIME allowlist are rejected:

```python
from linktools.ai.model import create_model_binding

binding = create_model_binding(api="openai",
    model="your-model",
    input_types=["audio", "document", "mime:audio/*", "mime:application/pdf"],
)
```

For `lt ai run`, `lt ai acp`, and `lt ai web`, the existing
`.linktools/config.yaml` uses the same strings:

```yaml
model: your-model
input_types:
  - audio
  - document
  - mime:audio/*
  - mime:application/pdf
```

The model package directly re-exports Pydantic AI's `AudioMediaType`,
`ImageMediaType`, `DocumentMediaType`, and `VideoMediaType` Literal types with
their SDK names and identity. Category expansion uses those SDK sets, rather
than treating a category as a wildcard. For example, `audio` means the SDK's
known audio MIME values; `mime:audio/*` permits the whole audio family.
Custom values such as `mime:application/x-private` remain supported. Bare MIME
strings, `mime:*/*`, and partial wildcards are not accepted; actual attachments
still need concrete MIME types. Text files can be selected explicitly, for
example with `mime:text/plain`, without changing ordinary prompt text handling.

Capture expands categories, normalizes, deduplicates, and sorts the MIME values.
Model diagnostic metadata stores the resolved `input_mime_types` list, not
model identity. Restore resolves the current binding by registered ID and validates
new inputs against its current permissions and SDK support. Callers own consistency
when changing configuration. `input_mime_types` is the diagnostic/display field,
not the Python or YAML authoring argument. Web settings show the current resolved
MIME values rather than authoring category labels.

The allowlist declares application permission, not guaranteed provider support.
SDK encoding restrictions and existing resource limits still apply. Transport
selection is internal; no extra status, transport, passthrough, or per-MIME
byte-limit configuration is needed.

Configure attachment permissions with `input_types`. Captured model contracts
must contain the resolved `input_mime_types` list; missing permissions do not
implicitly allow attachments. Configuration changes under the same registered ID
do not change model identity or block restoration; current attachment checks still apply.

Execution file input uses the same durable boundary:

```python
result = (await agent.run(
    "分析这些截图",
    files=("screenshots/overview.png", "screenshots/details.png"),
)).result
```

When a file must be captured as part of the accepted prompt, use the pure
`WorkspaceFileInput` value. Runtime reads it through the configured workspace backend and
preserves its order and optional opaque identifier:

```python
from linktools.ai.core import WorkspaceFileInput

result = (await agent.run(
    ("Review this evidence:", WorkspaceFileInput(
        "evidence/report.txt",
        mime_type="text/plain",
        identifier="report-1",
    )),
)).result
```

The workspace backend canonicalizes logical paths before reading them and preserves every input occurrence. Passing the same path twice therefore produces two attachment occurrences with distinct execution-local `attachment_id` values, while their content digests may be identical. The initial model request receives each file as `BinaryContent` together with its canonical Workspace path, and the captured bytes are recovered from Runtime storage rather than reread from the Workspace during retry or recovery. After a complete model response consumes that binary input, Runtime keeps only lightweight file/path context in the active model context, so later agent-loop requests, Session turns, and forks do not repeatedly resend the bytes. The raw transcript remains lossless.

For new Agent configurations, select `read_file` to preview text or attach supported files (`read_file(path=[...])`; use `as_file=True` for whole-text input). See [file tools and model input](docs/file-tools.md) for format capabilities, bounded reads, exact edits, minimal toolsets and migration. Use `read_file(path=[...], as_file=True)` for whole-file inputs. It applies workspace, path, approval, and repository-instruction boundaries, preserves duplicate occurrences, and sends those files only to the next model request. Runtime binds those occurrences to the originating tool call before the content enters model history, so parallel tool calls do not require transcript-order inference. A later complete model response consumes them under the same transient rule. Agent-backed Task nodes use `Task.from_agent(...)` and `AgentTaskInput`; place workspace paths in its `files` field and prompt content in `prompt`. TaskEngine materializes those inputs through the bound Agent execution port at graph admission, or when accepting a dynamically expanded batch, before dependent nodes run. Replaying an accepted graph does not reread the source files; graph state retains the captured input objects. Delegated subagents use the same explicit execution-input rules.

Attachment delivery evidence is available through `runtime.history.attachment_facts(...)` and `History.open(...)`. The structured facts distinguish `accepted` from `included_in_request`, expose known media type/size/digest, request association, and the optional opaque `input_identifier` originally supplied by the caller. Runtime does not interpret or synthesize that identifier for Workspace or `read_file` inputs, and keeps `processing_status="unknown"` unless it has verifiable provider-specific evidence. External URL references are not downloaded just to manufacture size or digest facts.

### Agent-backed Task graphs

Configure Agent-backed Task definitions through `Task.from_agent` and `runtime.tasks.create`, and put prompt,
parameters, and Workspace paths in `AgentTaskInput`:

```python
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.task import Task, TaskGraph, TaskNode

task = Task.from_agent("writer-task", runtime.agents.get("writer"))
graph = TaskGraph(
    "draft-1",
    (TaskNode("draft", task=task, input=AgentTaskInput("Say hello.")),),
)
engine = await runtime.tasks.create(task)
run = await engine.start(graph, idempotency_key="draft-1")
await run.wait()
result = await run.result("draft")
```

Agent task prompt content supports native user content such as `BinaryContent`
and `WorkspaceFileInput`. Runtime stores its captured bytes as part of the
accepted graph input so retries and recovery do not reread the source files.

`TaskNode.timeout_seconds` also limits Agent-backed nodes. The interval starts at
that execution's first durable start and covers its model, tool, and delegated
subagent work. Recovery derives the same absolute deadline from the stored node
and original start time; it never grants a fresh interval or dispatches expired
work. This is an execution limit, separate from an HTTP timeout or a caller's
`run.wait(timeout_seconds=...)` observation limit. Applications can map their own
configuration into `TaskNode.timeout_seconds`; Runtime does not interpret business
metadata.

A graph's `RunBudget.deadline_at` can shorten the node deadline. The earlier limit
wins (the graph deadline wins a tie), without replacing the graph's shared model,
tool, or token budget. On expiry, Runtime requests execution-tree cancellation
and reads back its outcome. Confirmed cancellation yields a failed node with
`EXECUTION_WAIT_TIMEOUT` (or `EXECUTION_USAGE_LIMIT_EXCEEDED` for the graph limit),
while the underlying execution remains cancelled. Unconfirmed cancellation or
external effects stay `RECOVERY_REQUIRED`; cancellation settlement has a separate
five-second bound. A result already completed within its deadline remains valid
when read later. Neither an absent node timeout nor an absent graph deadline adds
an execution deadline. Automatic recovery checks the same deadline before
relaunching an execution, including deadlines inherited from Task-bound ancestors.
Missing invocation evidence fails closed rather than granting fresh time.

### Runtime context and execution queries

`Runtime.open()` is the stable Runtime construction entry point. Use
`ExecutionContext` to provide the application object, correlation, and
low-cardinality metric dimensions. Tenant identity belongs to Persistence:

```python
from linktools.ai.core import ExecutionContext

context = ExecutionContext(app)
async with Runtime.open(
    "web-chat", storage=storage, tenant_id="tenant-a",
    features=features,
    context=context,
) as runtime:
    ...
```

`await runtime.close()` retains its default cancellation semantics. For a planned
worker restart, use `await runtime.handoff()` before releasing the application's
owner lease. This is a terminal lifecycle operation, not a pause of the same
Runtime. It stops admission, drains in-flight tool
settlement, and stops local producers without turning infrastructure shutdown
into user cancellation. Successful handoff closes owned resources; a later
`close()` or context-manager exit does not cancel the preserved executions.
Cancellation of the handoff caller does not abandon its owned cleanup task.
Retry `handoff()` or `close()` to join that same cleanup after a failure.

Handoff requires durable execution and checkpoint storage, and every active
producer must have been admitted with native restart checkpoints. Eligibility
uses those admitted guarantees, not the startup or current feature declarations;
an idle Runtime does not require a checkpoint capability. An unfinished admission
raises retryable `RUNTIME_DEPENDENCY_NOT_READY`; retry after admission settles.
Volatile pending turns and producers without a checkpoint guarantee raise
`CAPABILITY_REQUIRED_MISSING`. These rejections leave the Runtime usable. Runtime coordinates
its bound Evaluation and Task domains before releasing Agent execution and owned
Persistence. For independently opened domains, close or hand off dependent Task
engines before handing off the Agent Runtime they borrow. A handoff cannot
replace an already-started default close and reports an error instead of claiming
that cancelled executions were preserved.

A fresh Runtime using the same namespace, tenant, stored objects and compatible
captured definitions resumes through the existing public control operation:

```python
handle = await replacement.executions.recover(
    execution_id,
    principal=authorized_actor,
    idempotency_key="known-owner-handoff",
)
```

An already-open replacement can also call `executions.recover()` for a
`FINALIZING` execution with a persisted terminal handoff. Recovery finishes that
prepared result publication without launching a new model/tool producer or
changing its generation. Repeated keyed recovery converges on the same result. An unprepared
`PENDING_START` without a durable checkpoint reports `EXECUTION_NOT_READY`;
recovery does not fabricate its missing input or an execution checkpoint.

The execution ID, admitted principal and session binding remain unchanged.
Completed tool results retain their operation-ledger identity; unknown external
effects remain `RECOVERY_REQUIRED` and must not be blindly replayed. Pending user
cancellation retains precedence. New control requests on the closing Runtime
are rejected; another Runtime can use the existing durable cancellation APIs.
Applications still own liveness/lease policy before takeover. Handoff does not
provide a network discovery service, shared filesystem, or replicated Workspace.
Filesystem and local SQLite storage require access to their original data;
cross-node recovery requires shared durable SQL and object storage. A tool that
cannot settle can keep handoff pending: a successful return never means that a
still-running local side effect has been abandoned.

Execution metadata is available through the authorized public query surface:

```python
from linktools.ai.execution import ListExecutionRequest

page = await runtime.executions.list(
    ListExecutionRequest(
        principal=runtime.default_principal,
        session_id="chat-1",
        agent_id="audit",
    )
)
```

`History.open()` provides the same read-only execution metadata and
history projections without loading model bindings or compiling Agents. Pass the
same Persistence and explicit authorization policy. Routes and caches belong to
Persistence; read-only opening does not activate hooks or metrics recording.
Independent History cannot read another producer's transient body staging; use
`runtime.history` for its local transient view and inspect availability flags.
Use `list_sessions(principal=..., cursor=..., limit=...)` for a paginated session
list. `messages(session_id, principal=..., cursor=..., limit=...)` returns an ordered
`Page[ModelMessage]` from a fixed committed history prefix, including system,
user, assistant, tool and attachment parts. It does not filter messages into UI
text, include uncommitted staging, or inherit a fork parent's later suffix.
The reader resolves stored content references in batches rather than asking the
caller to join Trace, Execution and object storage.

`session_detail(session_id, principal=..., max_age=0)` returns a coherent
`SessionDetail` containing session metadata and timeline entries, including
canonical structured output and authorized pending-turn coordination. Set
`max_age` to reuse the shared session-display cache policy. To inspect status
without loading usage, use `inspect_execution(..., include_usage=False)`;
configured coordination also supplies pending executions. These reads do not
initialize models or assets or activate recovery writes.

`inspect_execution()` returns safe durable summaries for binding, input,
output, timestamps, usage, and errors; it does not return prompt/output bodies
or raw error diagnostics. Its optional `ExecutionInfo.capability_refs` contains
immutable `linktools.ai.spec.CapabilityRef(kind, id, revision)` values from that
execution's frozen Agent binding: selected tools, Skills, MCP servers, runtime
capabilities and directly allowed child Agents (`kind="agent"`). The main Agent
identity remains `agent_id`. An Agent with no selected capabilities returns `()`;
non-Agent executions return `None`. `scan_recent_executions()` exposes the same
projection after authorizing each execution. This is the execution's bound
capability set, not the current catalog and not evidence of an actual tool call,
child execution, or Skill body read. MCP entries identify bound servers, not
their expanded remote tool lists; built-in helper tools are not a separate
catalog in this field. No descriptions, prompts, resource paths,
MCP arguments or model configuration are included, and projection adds no
repository or object reads. Existing `ExecutionInfo` constructors may omit the
new field; it defaults to `None`.

The same capability identity projection belongs to
`AgentBindingContract.capability_refs`, so it is usable before persistence and
after restore, without a Runtime or Trace UI. History delegates to this binding
property rather than defining a second selection rule:

```python
binding = compiler.bind(compiled_agent, output=None).binding_contract
refs = binding.capability_refs
restored = AgentBindingContract.from_payload(binding.to_payload())
assert restored.capability_refs == refs
info = await runtime.history.inspect_execution(execution_id, principal=principal)
# info.capability_refs describes this execution's binding, including derive overrides.
```

The projection preserves selected capability order and then direct child Agent
references. It does not recursively include a child's selected capabilities or
replace the separate main Agent/Task identity. A compiled Agent must first be
bound to resolve exact direct child revisions; inspection never guesses them
from a current catalog. TaskGraph Agent nodes use their own execution bindings;
application-owned Tasks do not acquire inferred Agent capabilities.

`result()`, `history()/trace()`,
`transcript()/model_interactions()`, `task_graph()`,
`list_execution_events()/list_task_events()`,
`usage()/graph_usage()`, `attachment_facts()`,
`task_result()/task_result_ref()`, and `artifacts()` are owned by the same
authorized query composition. Execution list and detail cursors are opaque namespace-bound continuations;
authorization is rechecked for every query. Paged detail queries fix the
committed high-water captured by the first page; restarting from the first page
can observe newer facts.

Execution and TaskGraph watch events carry opaque resumable cursors. The cursor
is bound to namespace, tenant, resource identity, content mode, and the durable
positions of the relevant execution streams. A cursor produced with
`include_content=False` cannot be reused with `include_content=True`.
TaskGraph replay captures a fixed durable prefix and emits the same event model
with resumable cursors; it does not invoke models, task handlers, or external
systems. `dependency_policy="all_succeeded"` is the default and blocks a node
when a dependency cannot succeed. `all_terminal` waits for every dependency to
finish, then permits execution regardless of their outcomes. `any_succeeded`
also waits for every dependency to finish, then permits execution only when at
least one succeeded. With no dependencies, `all_succeeded` and `all_terminal`
are ready; `any_succeeded` is blocked. A dependency block is recorded as
`BLOCKED` with `TASK_DEPENDENCY_FAILED` and never invokes the handler.

Handlers that run after terminal dependencies receive `dependency_states` for
all declared dependencies, while `dependencies` contains result references
only for successful dependencies. `failure_policy="propagate"` is the default
and includes node failures and dependency blocks in the graph's final status.
`failure_policy="isolate"` keeps those node outcomes visible but excludes them
from the graph's failed/blocked aggregate. It does not change scheduling,
cancellation, recovery, or retry behavior. An isolated graph can therefore
finish `SUCCEEDED` while individual nodes failed; inspect node outcomes when
all-success matters. Cancellation remains part of the
normal node aggregate and is never isolated by `failure_policy`.

Whole-graph cancellation is a separate durable control intent. If cancellation
wins before the business graph reaches a terminal state, the graph converges to
`CANCELLED` after active work settles while preserving each node's actual
terminal outcome; `RECOVERY_REQUIRED` still takes precedence. Task cancel
callbacks and `TaskNodeRunner.cancel()` are replay-safe control cleanup hooks:
a `RUNNING` or `EFFECT_UNKNOWN` cancel may invoke them again after process
loss. Observer callback failures are reported as `OBSERVER_FAILED` and do
not fail the graph or retry nodes.

Execution and TaskGraph observation streams also expose
`MODEL_REQUEST_STARTED` and `MODEL_REQUEST_FINISHED`. The request key is
`(execution_id, agent_run_seq, model_request_seq)`; a started event means
the Runtime accepted a logical handler call, not that a provider received
network traffic. Default lightweight observation keeps only request identity,
purpose, retry index, status, timestamps, duration, safe error code, and
request-level usage. It never includes prompts or response text. A successful
handler call that later fails output validation remains successful, and the
retry is a separate request.

An uncursored `model_interactions(include_content=False)` query captures a fixed
set of request identities: it includes RUNNING requests and terminal requests visible when
the query starts. RUNNING items have known `started_at`; `finished_at`,
`duration_ns`, `usage`, and `error_code` are `None`. Usage is never shown as
zero before it is known. Passing explicit `cutoffs` fixes request identities to
those high-water marks; it does not switch to a second query mode. `cutoffs=()`
selects an empty snapshot. Cursors retain their captured high-water marks but
do not freeze lifecycle state: a captured RUNNING request may be terminal when
read later. Root queries include recursive descendants; selecting a SUBAGENT
reads only that execution. Retained model interactions and aggregate `usage()`
read committed active identities; explicit TRANSIENT routes use process-local
history. Running and interrupted requests retain unknown usage as unknown. See the
[history guide](docs/runtime-history.md) for query scopes and content budgets.

The live event buffer can fall back to durable replay before an uncommitted
start event is delivered. Clients that need to show every active request should
refresh the owning Runtime's `model_interactions(cursor=None, cutoffs=None,
include_content=False)` on subscription and reconnect, and while the execution
is active. Merge event and history rows by request key, with terminal state
taking priority over RUNNING. The history refresh is independent of the event
buffer and does not advance an event cursor.

Downstream code must not scan `ExecutionRecord`, codec data, `StateStore`, or
private repositories directly. The current pre-release wire contract stores
both policies and an explicit input-semantics discriminator on the single
`task_node` wire type. Generic Task inputs remain complete JSON; only Runtime-resolved
Agent nodes project prompt intent independently of its stored representation.
Superseded development shapes, including nodes without policy fields or the
input-semantics discriminator, are rejected rather than guessed. Existing unfinished
development tasks may need to be submitted again; this change does not migrate them. Published-version fixtures and readers are added only when a real
compatibility commitment exists.

## 7. Runtime storage

`Runtime.open()` owns a Persistence scope with explicit storage, namespace and tenant; storage selection belongs to the application:

```python
from pathlib import Path

from linktools.ai import Runtime
from linktools.ai.persistence import PersistenceStorage

runtime_root = Path("/var/lib/linktools/runtime")
storage = PersistenceStorage.sqlite(runtime_root / "runtime.db")

async with Runtime.open("service-runtime", storage=storage,
    features=features,
) as runtime:
    ...
```

`PersistenceStorage` supports in-memory, filesystem, SQLite, and SQL backends. Repository domains keep their ownership, transaction, recovery, and retention rules; `Persistence.open()` owns the storage composition. Advanced callers can open Persistence independently, use `Runtime.open(persistence=...)`, and pass the same Persistence to TaskEngine, `History.open(persistence=...)` and `Snapshot.create(persistence=...)`; readers do not need Agent features or activate executors. Offline export requires a caller-owned `SnapshotExclusiveGuard` that quiesces related writers and object cleanup; a read-only `PersistenceStorage` handle alone is not that boundary. The supported archive flow is: quiesce writers and object cleanup, export through a read-only `PersistenceStorage`, restore into an empty staging root, verify required history and object references, then let the application publish that staging root. `restore_snapshot()` restores data but is not itself an atomic publication primitive. Snapshots include Persistence-owned objects only. Retained Rule, Skill and MCP resource bytes remain Asset-owned and are not copied into Persistence snapshots. Reopened executions resolve current declarations through the supplied AssetStore; retained tool results and effect receipts remain original. Keep the corresponding AssetStore available for resource reads.

For native checkpoints in the same SQL resource as Runtime control state,
enable Execution checkpoints. Runtime creates and owns the adapter whether it
owns or borrows Persistence.

```python
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

features = RuntimeFeatures("checkpointed-runtime", defaults={"execution": {"checkpoints": True}})
# Add the application's model and Agent declarations to these features.
storage = PersistenceStorage.from_root(runtime_root, exclusive_writer=True)
async with Runtime.open("service-runtime", storage=storage, features=features) as runtime:
    ...
```

Execution checkpoints capture accepted input and tool-call frontiers. Native SQL
sessions opt in separately with `SessionCapability(checkpoints=True)`. Advanced
hosts may instead register native Harness `StepPersistence(store=steps)` with an
explicit store and close that store after Runtime exits. Do not combine it with
the Runtime-owned Execution option.

The borrowed native store exposes physical checkpoint records. Runtime writes a
`linktools.ai.native-checkpoint` envelope under the last message's
`linktools.ai.checkpoint-state` metadata key to keep output retry usage in the
same durable snapshot, without a second retry-state store. The envelope preserves
the original metadata, including same-named application keys. An empty context
uses a removable empty request carrier. Do not pass physical snapshot messages
directly to a provider or treat them as application history. Use
`OfficialStepReader(store)` from `linktools.ai.persistence.runs` for decoded
snapshots and checkpoints; Runtime's SDK adapter and recovery/history readers
perform this restoration before using messages. Decoded snapshots retain retry
usage for the same execution. An upstream snapshot without the Runtime envelope
has unknown retry usage, not zero. Reads and recovery do not rewrite the physical
snapshot. Caller ownership controls resource lifetime, not the encoded wire view.

The SQL adapter keeps checkpoint retry usage in the snapshot descriptor and
deduplicates the underlying business messages independently. It reconstructs the
same native envelope when reading, checking the original envelope-message digest
to reject changed retry usage or snapshot bindings. Message JSON uses UTF-8
without ASCII escaping. This changes only the SQL storage representation, not
the native store's returned snapshots, conversation retention, or recovery budget.
The snapshot descriptor uses `VARCHAR(1024)` and is limited to 1024 serialized
UTF-8 bytes. Oversized descriptors fail before snapshot persistence rather than
being truncated by non-strict MySQL. This bound does not limit message bodies.
Provision new data with the current writer and reader; no older development-data
migration is performed. Snapshots retain a content-addressed sequence root rather
than a complete set of message-reference rows. The immutable balanced forest
shares existing prefixes across snapshots and runs while preserving repeated
messages, shortened histories, and branches. Stored sequence nodes and message
bodies remain until explicitly coordinated cleanup; pruning only releases roots
and keeps snapshot replay identities.

`await steps.purge_unreferenced_content(exclusive=guard)` reclaims only sequence
nodes and message bodies no longer reachable from any retained snapshot in that
namespace and tenant. It preserves complete and interrupted snapshots, shared
branches, run records, and pruned replay tombstones. The guard is the caller-owned
`SnapshotExclusiveGuard`: stop and drain every user of these native tables and
close every other adapter before entering maintenance. Do not resume an old
adapter whose confirmed-content cache predates cleanup. The maintenance adapter
clears its own caches even if cancellation or commit acknowledgement fails.

Cleanup validates each live sequence and the presence of its bodies before
performing atomic deletion. It uses three namespace-scoped metadata SELECTs per
attempt and batches deletes; it does not download message bodies or reclaim
external media. This is a full offline metadata scan, not bounded online GC, and
its reads are separate from the normal save/recovery budget. The returned
`StepContentCleanupResult` reports confirmed deleted and retained row counts.
An unknown or cancelled result does not confirm reclamation. Reconcile by
inspecting or repeating cleanup under another exclusive window; never reuse
pre-cleanup adapter caches. Repeating successful cleanup is harmless.
This operation does not retire snapshots, choose terminal executions, replace
an execution's retained evidence, or publish a cold execution archive.

Snapshot publication adds no existence reads. A nonempty latest snapshot uses
one header read and one bounded sequence/body query. MySQL 5.7 uses a finite
union of tree frontiers; SQLite and PostgreSQL use a bounded recursive query.
This reduces retained prefix references, not the cost of returning a full history:
every save still encodes its supplied messages, and full recovery still returns
the requested message bodies with their integrity metadata.

The adapter uses Persistence's namespace and tenant and borrows the exact
Execution SQL context, including a local SQLite writer owner when configured.
Native checkpoint writes can therefore join the Runtime control transaction.
It does not open another engine, add another database file, or acquire a separate
writer lease. Close or hand off Runtime producers before closing the adapter;
Persistence owns the physical resource and closes last. A borrowed shared SQL
engine remains owned by its caller. Read-only Persistence and in-memory Execution
routes reject this factory; explicitly ephemeral applications can use the native
`InMemoryStepStore` instead, without a durability or atomic SQL guarantee.

A newly initialized local database includes the native tables needed for its
configured persistence domains. The complete SQL checkpoint layout includes
the StepStore tables as well as Runtime-owned run admissions and tool operations.
`create_step_store()` does not inspect schemas, create missing tables or
migrate existing databases. Shared SQL must be provisioned explicitly. Missing
or incompatible native tables fail at the first affected operation. Use
`validate_sql` with metadata appropriate to the deployed schema; for the
complete schema use `build_sql_schema_metadata()` from `linktools.ai.migrate`.
Existing pre-release checkpoint records and archives are not implicitly migrated.
The local CLI now stores native steps in `runtime.db`; previous standalone
`steps.db` records are not imported or read as a fallback. Existing `runtime.db`
files without the current native schema require explicit provisioning or a new
local root. Reopening a current database is not a migration of earlier CLI data.

Native `StepPersistence(store=...)` is another caller-owned backup resource.
Quiesce writers and back up its database consistently with Runtime control state.
For a colocated `SqlStepStore`, back up the entire Runtime SQL database,
including its native StepStore and Runtime-owned tables. Back up any external
MediaStore consistently with it.
For `from_root`, one SQLite online backup of `runtime.db` includes both control
and native checkpoint rows. Filesystem objects and Asset history still require
their own consistent backup after writers and cleanup have been quiesced.
Portable export supports executions with an admitted, verifiable checkpoint
source in the built-in colocated SQL store without an external tool-effect
ledger. A missing portable source returns `SNAPSHOT_UNSUPPORTED`;
a mismatched owner is rejected. Merely having native tables does not prove
source ownership. See the
[backup boundary](docs/storage-caching.md#native-stepstore-backup-boundary)
for the distinction between portable export and a physical backup.


SQLite-backed `PersistenceStorage` supports the built-in durable TaskGraph scheduler without a SQLite-specific launcher or an external lock. Normal internal Task optimistic-CAS races are reread and converged by the Task domain. Durable ToolOperation terminal persistence is also lease-aware: a same-lease heartbeat racing terminal persistence is reconciled without replaying the tool effect. Genuine ownership, fence, idempotency, tool-result, effect-unknown, integrity, and storage errors remain observable. A newly created local SQLite database initializes the schema for its configured persistence domains; an existing database is not automatically validated, migrated, or repaired. When `object_store` is omitted, durable SQLite Runtime objects are stored in the same database through the built-in `ai_objects` and `ai_object_chunks` tables. An explicitly supplied ObjectStore remains available when object payloads should live outside SQLite. External SQL backends still require explicit schema provisioning/migration. Process workers must initialize their own Runtime and SQL engine inside the worker process; initialized Runtime, engine, session, or connection objects must not be reused after `fork()`.

SQL Runtime, Asset, and Metrics initialization and ordinary reads do not inspect
table schemas by default. Schema diagnostics are an explicit deployment or
maintenance operation; without them, an incompatible database may fail at its
first affected query. Normal persisted-data, ownership, and integrity validation
still applies. To check a database provisioned with the complete schema:

```python
from linktools.ai.migrate import build_sql_schema_metadata
from linktools.ai.storage import validate_sql

await validate_sql(engine, build_sql_schema_metadata())
```

For a database provisioned only for selected Runtime domains, use the same
public domain selection as provisioning; include ObjectStore tables when the
Runtime uses its default SQL ObjectStore:

```python
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence.schema import build_runtime_sql_metadata
from linktools.ai.storage import build_object_sql_metadata, validate_sql

metadata = build_runtime_sql_metadata(frozenset({
    PersistenceDomain.CONVERSATION, PersistenceDomain.EXECUTION,
}))
build_object_sql_metadata(metadata=metadata)
await validate_sql(engine, metadata)
```

Asset-only diagnostics similarly use the public `build_asset_sql_metadata()`
plus `build_object_sql_metadata()` when the default SQL ObjectStore is used.
Metrics already provides `validate_metrics_database(engine)` and
`validate_metrics_sqlite(path)` in `linktools.ai.migrate`; neither runs on normal
store access. Explicit `provision_*` calls still create and validate their
requested schema. The existing explicit
`SqlStorageContext.initialize(metadata=...)` also remains supported. No schema
configuration flag is required.

Durable local execution and recovery are provided by Runtime persistence and recovery
checkpoints and do not require an external workflow server. Harness provides the
Planning, Memory, StepPersistence, and context-compaction capability behavior,
while LinkTools remains the durable owner of plans, Memory records and mutation
receipts, execution history, and the raw transcript. Memory content continues to
persist through `MemoryRepositories` and `ObjectStore`. Compaction only rewrites the
request context projection; it never rewrites the raw transcript.

State aliases are scoped binary addresses. The `tool_call` alias contains
namespace, tenant, domain, relation, agent-run ID and tool-call ID, each encoded
as a two-byte big-endian UTF-8 byte length followed by the exact UTF-8 bytes.
The scope remains explicit because public repositories can share one bare or
custom StateStore across namespaces and tenants. Tool run and call IDs retain
their 128-byte limits; with a 256-byte namespace, 128-byte tenant, `checkpoint`
domain and `tool_call` relation, the alias can reach 671 bytes. Generic State
alias addresses allow 1–1024 bytes. SQL stores the alias as binary data and
indexes both uniqueness and target cleanup within its store. Snapshot and codec
transport uses canonical lowercase hex without changing the binary address.
The representation removes alias JSON serialization and SHA-256 hashing without
an extra query or mapping table. Repeating scope costs bytes and preserves the
shared-store isolation contract; it is not a storage or speed improvement claim.


### Workspace relocation

Workspace has no independent persistent identity. `Workspace.root`, Runtime storage paths, SQLite paths, SQL endpoints, ObjectStore locations, and storage topology are deployment details. The Runtime persistence identity remains the explicit `namespace` plus tenant supplied to `Persistence.open()`.

`ObjectStore` describes object operations, not local filesystem discovery.
`FilesystemObjectStore.root` exposes that concrete backend's normalized root.
`Snapshot.create()` automatically excludes known Persistence state paths and
built-in filesystem object roots, including the snapshot destination, from
Workspace content. An opaque custom object store with local files must pass its
source and destination roots through `workspace_exclude_paths=(source_root,
snapshot_root)`. These additional physical paths are resolved like other local
paths and affect only Workspace capture, not referenced persistence objects.
Remote and in-memory custom stores need no exclusions.

Custom providers migrating from `ObjectStore.local_paths()` must move those
paths to the snapshot call; the method is no longer queried. Runtime/Persistence
status keeps `object_store_paths` for known built-in filesystem roots and reports
an empty tuple for opaque providers; it does not inspect custom deployment paths.

Moving a Workspace therefore does not require preserving or regenerating a Workspace ID. Restore Workspace files and Runtime storage consistently, reopen the Runtime with the same logical namespace and tenant, and normal durable recovery continues to use the captured execution inputs and
Asset-version-pinned Skill resources. A separate `Runtime.restore()` migration step is not required.

## 8. Execution failure diagnostics

`execution-error-diagnostics-v1` extends failed execution results with durable diagnostic context while keeping the existing safe error contract unchanged:

```python
result = (await execution.wait()).result

result.error_code
result.safe_error_details
result.error_diagnostics
```

`error_code` remains the stable machine-readable classification used by Runtime control flow. `safe_error_details` remains the stable, explicitly selected mapping for ordinary application handling; it is not an automatically filtered copy of exception text.

For recognized PydanticAI, OpenAI and Anthropic SDK failures, the optional
`safe_error_details["provider_error"]` mapping carries only supplied `type`, `code`,
`param` and `request_id` identifiers. Types and codes are at most 64 ASCII letters,
digits or underscores; parameters are bounded dot/index field paths; request IDs
are bounded `req_` identifiers or UUIDs. Parameters and request IDs are at most
128 characters. Missing, malformed and unsupported identifiers are omitted, not
inferred from messages or response bodies. The mapping survives public History
reads and reopen. With referenced-content lifecycle omission, only known provider
category/code vocabulary and standard request-field path segments survive; unknown
identifier-shaped strings are also omitted because they may echo input. This is
conservative diagnostic retention, not a provider acceptance registry. It does not
change error classification, retry policy or diagnostic retention. It never
includes provider messages, arbitrary payload fields, headers, credentials or URLs.

A failed execution may additionally expose `error_diagnostics` with:

- `exception_type`: original exception class name, at most 256 Unicode code points;
- `exception_message`: `str(original_exception)`, at most 2048 Unicode code points;
- `cause_digest`: 64 lowercase hexadecimal SHA-256 characters computed from the untruncated original exception type and message.

`exception_message` is diagnostic data, not a safe/redacted field. It may contain sensitive text already present in the originating exception. Runtime does not add prompts, model responses, headers, request payloads, or URLs to diagnostics, but it also does not redact the exception message. Applications should apply the same authorization and retention controls to diagnostics as to other execution investigation data.

Diagnostics are durable with the failed execution and are returned after Runtime restart through the normal public execution result and terminal event APIs. Current failed records carry an explicit diagnostic field; malformed records missing it are rejected. Successful and cancelled executions never carry diagnostics.

Diagnostics do not participate in error classification, retry decisions, TaskGraph scheduling, idempotency identity, or terminal-state decisions. The field meanings, truncation limits, and digest input above define `execution-error-diagnostics-v1`; incompatible semantic changes require a new diagnostics contract version.

The `ai run --json` terminal object includes `error_diagnostics`; ordinary non-JSON CLI failure text continues to report only `error_code` and `safe_error_details`.

## 9. Public API boundary

The top-level composition API is intentionally small:

```python
from linktools.ai import (
    Agent,
    AgentContext,
    RuntimeFeatures,
    Execution,
    Runtime,
    Session,
    Workspace,
)
```

Package-specific public contracts remain available from their owning packages,
for example `linktools.ai.asset`, `linktools.ai.model`, `linktools.ai.spec`,
`linktools.ai.capability`, `linktools.ai.workspace`, and `linktools.ai.runtime`.
`RuntimeFeatures`, `RuntimeFeaturesSource` and `RuntimeFeaturesResolution` are owned by `linktools.ai.runtime`;
`RuntimeFeatures` is also available from the top-level composition API.
Other package contracts include `AgentSpecAdapter`, `SkillSpecAdapter`, `MCPServerSpecAdapter`, `AgentDeclarationLoader`,
MCP selector helpers, `WorkspaceToolDeclaration`, and the
optional stdio sandbox protocols. `ErrorDiagnostics` is available from
`linktools.ai.errors`; its `to_payload()` includes collected original exception
chains and stack traces without display truncation or automatic redaction. See
[complete failure diagnostics](docs/runtime-history.md#read-complete-failure-diagnostics)
for authoritative reads, unknown historical fields and content-omission policies.

Private modules prefixed with `_` are implementation details. Downstream applications should not import Runtime execution infrastructure, state repository internals, or private compiler helpers directly.

### Watch and wait for operations

Execution, TaskGraphRun and EvaluationRun expose `watch()` and
`wait(on_event=...)`. All SDK waits and Agent/Session run/plan return
`WaitResult` with `result`, the acknowledged `cursor`, and optional
`observation_error`. `include_event_content` controls callback payloads only;
`watch` retains its `include_content` option. Graph wait additionally uses
`include_content` to choose whether its authoritative result includes raw node
inputs. Node outputs are read with `result()` or `results()`.
Use `raise_on_stream_error=True` to stop an observed wait promptly on a source
failure, then resume the same handle serially from `ObservationError.cursor`
after cleanup. The default still waits for the authoritative result; neither
mode cancels business work.
See [operation observation and migration](docs/task-observation.md)
for recursive execution trees, evaluation graphs, cleanup guarantees, and the
breaking SDK and StepEvent durable-wire changes. Existing development data is
not automatically migrated or deleted.

`Agent.plan()` and `Session.plan()` start real planner executions and wait for
an observation boundary, selecting plan-safe tools. They are not dry-run
previews and can invoke models and authorized tools. `run(planning=True)` stays
in run mode and enables the planning capability; it does not select plan mode. Evaluation `completion="complete"` means planned work
has settled; it does not assert that every target succeeded or every score is
valid. Inspect trial outcomes, score statuses, and report gates separately.
