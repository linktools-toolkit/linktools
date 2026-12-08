
# Tool identity and explicit Trace visibility

An ordinary `RuntimeFeatures.tool` receives an invocation-local `AgentContext`.
Its `tool_call` is an immutable `ToolCallIdentity` containing the admitted principal,
namespace, execution ancestry, session, agent and run sequence, plus the native
run ID, tool-call ID/name and retry count. It does not query history. These two
invocation fields, `tool_call` and `trace`, are absent outside a bound tool call.
Native SDK tools and capability hooks can instead use
`ToolCallIdentity.from_context(ctx)` and `TraceCapability.for_context(ctx)`. Both
Trace entry points provide a `TraceRun` handle for the original run, distinct
from the reusable `TraceCapability` declaration. Import `TraceRun` from
`linktools.ai.capability` for handle annotations. The handle exposes the
effective `commit` policy and `flush()`; configure observation on the
declaration, not the handle.

`model_request_seq` comes from the existing captured call provenance, including
restored calls. It is `None` when Trace does not establish that fact; `run_step`
and `retry` are not substitutes. Identity is correlation data, not a grant of
authority: application authorization still checks the admitted principal and
relevant resource policy.

`await context.trace.flush()` (ordinary tools) or
`await TraceCapability.for_context(ctx).flush()` (native hooks) explicitly publishes
the current run's already-captured Trace frontier. Successful return means the
source archive has confirmed publication, not merely that a write buffer accepted
data. A transient route without a source archive rejects this operation. Other
runs are not drained, future observations retain the selected batch policy, and
business/checkpoint state is not committed by this call. Cancellation and source
failures follow the existing publication settlement rules and never report a
successful barrier before confirmation.

Batch and terminal modes do not promise that a separate reader can see the current
call before this barrier. Prefer the direct identity when only correlation is
needed. An authorization hook requiring persisted evidence can explicitly flush
after that evidence has been captured. A flush does not synthesize later hooks:
for example, an outer hook running before Trace's tool-start hook cannot flush a
`TOOL_CALL_STARTED` event that has not happened yet.

## Partial delivery

A tool that processes independently completable items can return confirmed
results and actionable item failures in its ordinary result. When some but not
all requested items are confirmed delivered, the producer can also set
`ToolReturn.metadata[TOOL_DELIVERY_METADATA_KEY]` (import the key from
`linktools.ai.model.messages`) to `{"delivered": 1, "requested": 2}`. Counts
are JavaScript-safe integers with `0 < delivered < requested`; do not annotate whole-batch
rejection, unknown effects or complete delivery.

Tool execution remains `SUCCEEDED`. Live execution and Session observations,
Trace and History expose the optional `tool_delivery` summary (for example,
`"1/2"`) on the matching tool result. An absent summary makes no claim about
per-item completion. This annotation neither changes the model-facing result
nor authorizes retrying any item. Other return metadata is not projected by
this feature.

## Runtime boundary regression coverage

The upstream integration tests exercise these contracts with SQLite and both
batch and terminal Trace policies:

- A real root execution delegates to a child execution whose ordinary tool
  receives the child's execution ID, root/parent IDs, admitted principal and
  model-request provenance. An independently opened persistence reader sees no
  current call before the explicit barrier and sees the matching call afterward.
- A worker process exits abruptly after the first tool's explicit publication
  and checkpointed result. A fresh process reopens the Runtime, preserves the
  original execution/session/principal and captured Trace facts, and resumes
  with a new agent-run identity. The next tool's request sequence belongs to that
  new run, rather than being interpreted as an execution-global counter.
- Recovery does not repeat the first tool. Original source events remain intact,
  and the later call retains its own explicit publication boundary and provenance.

These tests use a deterministic model, the same authorized actor after restart,
and the currently supported single level of subagent delegation. They do not
claim recursive subagent delegation, a different recovery actor, remote model
provider behavior, or downstream application authorization acceptance.

## Subagent result data

New delegation receipts contain the child's true execution status and error,
its schema-validated output on success, and optional `data` from the child's
[recorded tool results](subagent-progress.md). Use `record` and `return` to choose
the fields and terminal outcomes. Failure or cancellation does not transform
confirmed data into a successful output or authorize replaying an effect.
The ordinary batch-tool coverage annotation remains independent. Existing
historical delegation receipts can still be read without reformatting or
rewriting their stored content.
