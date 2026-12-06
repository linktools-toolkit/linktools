
# Tool identity and explicit Trace visibility

An ordinary `RuntimeFeatures.tool` receives an invocation-local `AgentContext`.
Its `tool_call` is an immutable `ToolCallIdentity` containing the admitted principal,
namespace, execution ancestry, session, agent and run sequence, plus the native
run ID, tool-call ID/name and retry count. It does not query history. These two
invocation fields, `tool_call` and `trace`, are absent outside a bound tool call.
Native SDK tools and capability hooks can instead use
`ToolCallIdentity.from_context(ctx)` and `TraceCapability.for_context(ctx)`.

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

## Subagent result details

A host can register `RuntimeFeatures.subagent_result_projection` to attach
model-safe coverage and a business status to a successful `delegate_task`
result. The async projection receives a `SubagentResult` from
`linktools.ai.capability`, with the authorized principal, parent execution,
invocation and child execution IDs, and the child's confirmed terminal output.
It returns optional fields in a `SubagentResultDetails`:

- `business_status`: a dot-namespaced `code` (up to 96 characters, lowercase
  snake_case segments) and optional short `reason` (up to 240 printable
  characters). Supply sanitized text only, without underlying records, secrets
  or signed links. The SDK does not interpret status codes.
- `delivery`: JavaScript-safe integer `requested` and `delivered` counts,
  with `0 <= delivered <= requested`. Omit this if the scope is unknown.
  Only confirmed mixed delivery generates the existing partial-delivery
  annotation.

Project from the frozen deliverables and confirmed output, not live mutable
state, and never perform an effect. Native recovery can rebuild a missing
parent receipt from the same terminal child; an already committed parent
receipt is replayed without rerunning the projection. An unavailable projection
leaves the original successful result unchanged. Neither field changes
execution lifecycle, authorization, or retries. Failed child receipt
enrichment uses the existing `RuntimeFeatures.subagent_failure_projection`.
It receives the original child error code for diagnostics, not as a gate
for partial delivery. If the host supplies a frozen
requested count and confirms `0 < delivered < requested`, the SDK adds
`delivery_status: "PARTIAL_SUCCESS"` to the failure receipt alongside the
original error code and the host's confirmed facts in `details`. Once an
authorized child is terminal, both return channels carry `execution_id`,
`status`, and `error_code`. Successful returns contain the schema-validated
`output`; failed and cancelled children have a safe `error` message and do
not include `output`. An optional `delivery` or `business_status` describes
work independently of lifecycle. Free-form host notes and structured
references or gaps appear only under `details`. Failure and cancellation
retain the child's actual state and the existing tool failure channel, and
no effect is retried. Cancellation, uncertain writes, and results without confirmed mixed
coverage do not get a partial-success code. The SDK normalizes the standard
`delivery` and `business_status` fields before writing the receipt; invalid
standard fields are omitted without discarding separate confirmed facts.
Content-free observers project counts and the business code from that receipt,
not free-form status reasons.
