# File tools and model input

The model-facing candidates are `list_files`, `search_files`, `read_file`, and
`write_file`. Select only what the task needs using existing `allow_tools`,
`allow_skills`, and compiler `capability_filter`. Selection is not authorization.
No runtime enable-tools registry or implicit format converter is introduced.

| Task | Selected tools | Boundary |
| --- | --- | --- |
| Screenshot audit, complete manifest | read_file, search_files | Read-only; no commands or Skills |
| Screenshot audit requiring discovery | list_files, read_file, search_files | Only approved directories |
| Text editing | list_files, search_files, read_file, write_file | Existing write policy |
| Authorized format conversion with known paths | read_file, run_command, list_skills, load_skill | Select trusted Skills and existing CLI permissions |

The professional configuration selects `run_command` and `read_file` as tools,
plus a nonempty `allow_skills` to materialize `list_skills` and `load_skill`.
Add discovery/search only when required. The public FileSystemCapability tool catalog contains
only those four entry points; `file:read` selects the three read tools and
`file:write` selects `write_file`. Backend implementation helpers do not become additional public model tools.
New writes create necessary parent directories within the authorized workspace;
exact replacement uses the same `write_file(..., old_text=...)` entry point. An edit-only authorization must
not be silently migrated to `write_file`, which can also create and overwrite
files; choose an explicitly restricted host operation or reject that migration.
The minimal writer example explicitly selects the four file tools.

The OpenAI Chat, OpenAI Responses and Anthropic Messages adapters own their
protocol-specific input encoding. Declaring a MIME type does not make an adapter
support an otherwise unsupported wire format. File and business tools do not
encode provider-specific requests.

## What read_file can read

Recognition, transmission, and model understanding are separate decisions.
`inspect_file` uses a bounded authorized buffer with optional python-magic and
the system libmagic/database. Content detection is enabled only when both the
binding and native library/database initialize successfully. Otherwise it stays
disabled without repeated initialization attempts; ordinary reads/writes/lists
continue with honest extension/unknown hints. Install then restart to enable it.
An extension hint is not verified content.
Directory listings only give extension hints and never probe every body.
MIME recognition is not validation, safety approval, or proof of model support.

Bounded text previews do not require attachment permission. Binary files and
`as_file=True` require the configured model MIME permission and a supported
provider encoding. A refusal reports the relative path, size, MIME type and
reason without returning file contents. A batch remains atomic: one refused
item fails the call, rather than publishing a partial set of attachments.
PDF and Office files are not automatically converted or parsed as text.

* Text/log/CSV/JSON/XML and other recognized text use bounded UTF-8 previews.
  Invalid UTF-8 is replaced with `lossy=true`; an empty file remains readable.
* Images, PDF, audio, video, and other binary documents are attached only when the
  captured model route and actual SDK endpoint can encode them. Model declarations
  cannot make an unsupported SDK format encodable.
* `as_file=true` requests a whole input, including TXT/CSV. OpenAI Chat text-like
  binary inputs become `text-inline`; they are not native file blocks. A PDF
  file block is meaningful only for a route whose model supports PDF.
* Office, archive/container subtypes, and unfamiliar formats are not implicitly
  rendered, extracted, renamed, or unpacked. Use a selected trusted Skill and
  deployed CLI, or the host's existing authorized preparation stage.

All new model bindings use one `input_types` string list. Its empty default
rejects attachments; ordinary prompt text is unaffected. The names `image`,
`audio`, `document`, and `video` expand to the corresponding SDK Literal MIME
sets. Use `mime:` for exact MIME types or `type/*` families. There is no `text`
category; a text file can use `mime:text/plain`. Unmatched attachments are
rejected. A match does not bypass SDK encoding, workspace-provider authorization, resource
limits, or permissions.

The `vision` API argument and `--vision` CLI flag are not supported.
Provider-specific environment variables such as `OPENAI_VISION` and workspace
`vision` do not control attachments. For `ai-web`, `ai-run`, and `ai-acp`,
`LINKTOOLS_MODEL_VISION=1` adds image inputs and `LINKTOOLS_MODEL_VISION=0` removes them
without changing other `input_types`. Recovering a historical execution requires
a binding whose contract matches its persisted historical contract; an ordinary
new binding cannot substitute its empty allowlist for that contract.

### Minimal model declaration

```python
from linktools.ai.model import create_model_binding

binding = create_model_binding(api="openai",
    model="your-model",
    input_types=["image", "document", "mime:audio/*", "mime:text/csv"],
)
```

Python and YAML use the same token list. Category expansion is resolved at
capture into the canonical `input_mime_types` list; restore uses those stored
MIME values without repeating category expansion against the current SDK.
A category includes the SDK's known types, whereas `mime:audio/*` permits the
whole audio family. Custom MIME values remain available through `mime:`.

The host is responsible for verifying that its provider/model accepts the
permitted MIME types. Transport selection remains internal; there is no separate
status, transport, unknown-input, or per-MIME byte-limit configuration. The
adapter still checks whether the actual SDK input can be encoded.

## Read contract

`read_file(path, as_file=False, offset=None, limit=None, cursor=None,
full_metadata=False)` accepts one path or a nonempty ordered array. Repeated
paths are distinct occurrences. `files` contains only attachments;
`texts` contains only preview text, each linked by `input_index`.
A failing member publishes neither earlier text nor attachments.

When a Session turn uses the bounded preview surface without native checkpoints,
the model sees only `read_file(path, offset=0, limit=100)`: one text file,
a zero-based offset, and a limit of 1–200 lines. Batch reads, attachments,
cursors, and full metadata are not accepted by this surface. The following
details apply to the full tool when that surface is available.

Range/cursor/metadata arguments require exactly one text preview (a singleton
array qualifies). Default range is 200 lines. `offset` is zero-based;
`cursor` is opaque and mutually exclusive with offset. Only `full_metadata=true`
scans for a complete raw-byte SHA-256 and line count. A bounded preview without
that hash still permits an ordinary exact edit without a version assertion.
`truncated` means a requested range hit a budget; `eof=false` alone only means
more text exists. A giant line can continue within the same line via cursor.
A changed source rejects an old cursor. Mutable stat identity is not an immutable
multi-file snapshot or an external-process atomic CAS.

All batch entries count against the existing input-part limit. Source IO, bytes,
output and elapsed time are bounded; shrink the batch/range when rejected. Media
is checked before whole-body allocation. Parallel tool attachments are checked
again against the final request's aggregate binary budget.

Attachment occurrences are accepted separately from included-in-request facts.
After one complete logical model interaction, binary bodies leave active context;
interruption and transport retry do not prematurely consume them. Raw history is
unchanged. Mixed results retain attachment identity; only same-hash/same-range
text previews can be deduplicated in the compressed view. Basic previews without
a full hash remain intact.

Direct binary inputs carry one generated JSON metadata text block followed by the
binary content. For the separate `files` argument, these pairs precede the prompt
in the original file-list order. Explicit content arrays keep their authored
text/file order. Workspace inputs use this same block instead of a separate path
label. Its fields are `attachment`, `size`, `mime_type`, and `path` when known.
`attachment` is the existing content identifier: file-tool binding uses the
Runtime occurrence ID, while other inputs retain their caller/SDK identifier.
URL or absolute-host-path identifiers are not echoed. Paths come from authorized
structured input metadata, never from parsing arbitrary user text.

Workspace `inspect_file` facts and current `read_file` result
entries use `mime_type`; extension hints use `extension_mime_type`.
`read_file` retains `input_index` and `sha256` where applicable. `read_file` uses behavior revision 1: when files are returned, the native tool
result is `[metadata, *files]`. Text-only results retain their metadata object.
Old stored tool results remain readable without rewriting their fields. SDK content retains its
`media_type` field at the adapter boundary.
Runtime binding adds the existing attachment identifier to each new `read_file`
file entry. These tool results already carry the metadata; the files stay in the
same native tool result, associated with its `tool_call_id`, rather than becoming
extra user content. Each provider uses its SDK's native tool-result mapping (and
its standard fallback when that protocol cannot carry files inside a tool result).

After a complete response, active context retains the existing metadata and
removes only the binary content blocks, omitting the resulting empty user content
block while preserving tool call/return pairing. No consumed-content prefix is
added. Old stored labels and markers remain readable without rewriting raw history. Legacy
binaries lacking a reliable metadata association receive one metadata text block
when projected. URL inputs and uploaded-file references retain their existing
lifetime. Recoverable reference inputs use the explicit contract below; ordinary
`BinaryContent` still retains its original bytes in durable history.

## Recoverable reference inputs

Use `ReferencedContent` when the host can reliably retrieve the **same immutable
content** again. This is a property of the source contract, not of an object-store
brand, file extension, size or currently valid URL. A mutable source that returns
its latest value is insufficient. If the accepted version is no longer available,
the read fails; it must not silently substitute current content.

The input carries an existing `AssetVersionRef`, its MIME type and the existing
`CapabilityRef` of the authorized loader. Runtime persists that descriptor, not
another copy of the Asset bytes. The capability reference identifies the loader's
behavior namespace by `id + revision`; the Asset reference identifies one resource
version within that namespace. Its `layer_id` is a storage layer, not another
capability identity. No URL, credentials, host path or callback digest is needed.

Register one loader on the selected Agent. It may route multiple configured
origins, but must not probe unrelated readers to find one that accepts a reference.
The following example uses `HostApp.read_admitted_version`, an application-owned
operation, not a LinkTools API:

```python
from linktools.ai.capability import AgentContext, ReferencedInputsCapability
from linktools.ai.model import ReferencedContent
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.spec import CapabilityRef

source = CapabilityRef("capability", "recoverable-inputs", 1)

async def load_input(ctx: AgentContext["HostApp"], item: ReferencedContent) -> bytes:
    return await ctx.app.read_admitted_version(
        principal=ctx.principal,
        execution_id=ctx.execution_id,
        ref=item.ref,
        media_type=item.media_type,
    )

features = RuntimeFeatures("documents")
features.capability(
    ReferencedInputsCapability(load_input),
    id=source.id, revision=source.revision, scope="agent",
)

# `ref` and `media_type` come from the same host-authorized immutable manifest.
prompt = ["Inspect this document", ReferencedContent(
    ref, media_type=media_type, source=source,
)]
```

`read_admitted_version` must authorize the original admitted execution principal
and that execution's selected input membership **before** source IO. Possessing
a reference, a signed URL, a reader or a service credential is not authorization.
The MIME type must agree with the same trusted manifest: `AssetVersionRef` does
not contain a MIME type. Restored or imported references still require this check,
and their source must match the selected capability revision before the loader is
called. The host owns same-revision configuration consistency. A model-authored
reference is not an admitted input.

The host performs a bounded exact-version read and owns cleanup of any temporary
download. Prefer memory when suitable; otherwise use a per-execution temporary
directory excluded from workspace archives and backups, and remove the materialized
file on success, failure and cancellation before returning bytes. This does not
promise cleanup after an uncatchable process termination. Runtime verifies the
returned bytes against the reference's existing size and SHA-256 integrity
contract. It does not create a second Asset store or generic URL resolver.

Hydration happens only in an outbound provider-message copy. Frozen input,
input capture, tool-result persistence, checkpoints and prepared request traces
keep the reference. Existing input-part and aggregate byte budgets count its known
size; the configured MIME and actual protocol must support it. Native OpenAI Chat,
OpenAI Responses and Anthropic Messages adapters encode the temporary
`BinaryContent`; there is no model-name protocol inference or automatic size-based
Files API upload. No additional retry or external-tool replay is introduced.
Token counting, compaction and recovery may call the loader again. It must be a
read-only, repeatable exact-version read, not a one-shot external side effect.

A business tool returns `ToolReturn(return_value=[metadata, reference])` to keep
an attachment in its native tool result. A direct reference return is also
supported. Reference items must be direct results or top-level list items, matching
the SDK's native multimodal result shape; references hidden in JSON mappings or
nested sequences are rejected rather than silently serialized as text.
`ToolReturn(content=[reference])` remains an explicit request for additional user
content; Runtime does not move it into a neighboring tool result. Arbitrary return
objects retain their ordinary JSON-snapshot contract. A descriptor-like snapshot
is plain result data, never promoted into a readable or recoverable attachment.
Persisted reference-bearing returns cannot introduce executable tools. Native
results participate in the same MIME checks, byte budgets and safe trace policy
as user inputs, including parallel tool results.
After a complete logical model response, the active context retains ordinary
summary text and the original descriptor in its durable metadata, and no longer
hydrates that occurrence. SDK serialization and provider messages expose only
the summary, not descriptor fields or loader reconstruction parameters. This is not an automatic
semantic content summary. Pending or interrupted references remain recoverable.

Even with `TraceCapability(record_http_bodies=True)`, a request containing a
reference omits its entire raw HTTP request and response bodies. Each attempt's
diagnostics records `body_omission_reason="referenced_content_lifecycle"`; status,
request IDs, timing, counts and stream observations remain available. This is a
declared retention omission, not a capture error, empty body or proof of stream
completion. Provider failures likewise expose `content_omission_reason` while
retaining exception types, relationships and frame locations without arbitrary
messages, notes, source lines or echoed file content. Subsequent ordinary requests
retain their configured capture behavior.

This is opt-in. Existing `BinaryContent`, workspace file inputs and already-uploaded
`UploadedFile` references keep their contracts. `UploadedFile` names an existing
provider file; Runtime does not upload or delete it. Unrecoverable originals and
intentional long-lived outputs still require their existing storage policy. Old
history is not rewritten or purged, and moving an input into an output directory
does not make it an independently authorized operational artifact.

### Batch authorization and original producers

`ReferencedInputsCapability` accepts either the existing scalar `authorized_load`
callback or an optional `authorized_load_many` callback, or both. A batch-only
registration also supports `load(context, reference)` through a one-item batch.
Ordinary Python tools may call the same `load_many` operation explicitly. They
must still use the original admitted collection and the host authorization owner;
constructing a descriptor from model arguments does not admit it.

```python
from linktools.ai.capability import ReferencedInputResult, ReferencedInputsCapability
from linktools.ai.core import PromptLimits

async def read_admitted_batch(context, references):
    # One bounded metadata/authorization query for this same-source/admission batch.
    # This application operation checks the requesting context, original admission,
    # source MIME/ref membership and current revocation before reading any bodies.
    admitted = await host.authorize_original_inputs(context, references)
    values = []
    for item in admitted:
        data = await host.read_exact_version(item.reference.ref)
        values.append(ReferencedInputResult(item.reference, data))
    return values

inputs = ReferencedInputsCapability(
    authorized_load_many=read_admitted_batch,
    limits=PromptLimits(max_binary_input_parts=32, max_binary_input_bytes=64 * 1024 * 1024),
)
```

The host returns one `ReferencedInputResult` per requested occurrence, including
duplicates, in the original order. Each result carries the descriptor from trusted
metadata. The SDK compares the complete descriptor (source, MIME, Asset ref,
representation, reconstruction parameters, identifier and origin), verifies the
bytes' size and digest, and rejects a partial or reordered result. Batch-callback input
values are detached snapshots: changing them cannot redefine the expected batch.
`validate_batch` exposes the same descriptor snapshot and optional budget check.
It does not authorize or read anything. An empty batch returns an empty tuple.

Runtime and materialized native contributions share `load_selected`, which groups
provider reads by exact source id/revision and original namespace, principal,
execution and run. Different tool calls in that admission share one batch while
retaining each complete origin for host verification. Different runs remain
separate. Initial inputs without tool provenance form their own group and never
mix with historical origins. Runtime then restores the original occurrence order in the outbound copy. A configured
batch callback is invoked once for each such group per provider operation. There
is no grant cache across requests, counting, compaction, retries or executions.
Without a batch callback, the SDK keeps scalar reads and does not claim that the
host performed batch metadata authorization. Optional `limits` use the existing
`PromptLimits` contract and constrain explicit reads. Runtime additionally checks
its configured full-request input budget before provider hydration. Per-source
batch limits are checked over all its occurrences before producer grouping, so
splitting one source into several producers cannot bypass that budget.

New Runtime tool references carry `ReferencedInputOrigin`, projected from the
actual invocation: namespace, original principal, execution, Agent run id and
sequence, model request sequence, tool call id and name. Managed business,
Workspace and MCP projections bind this before their durable result receipt;
native capability tools bind it before SDK message/checkpoint projection. Native
`ToolReturn.content` remains additional user content but retains the same producer
facts. Parallel tool calls do not share mutable producer state. If Trace did not
capture a model request sequence, it remains `None`; neither run step nor retry
count substitutes for it. No managed operation id is fabricated.

Origin survives the descriptor, tool-result, message and native-checkpoint codecs.
Forwarding an already-bound reference preserves its original producer. The loader
receives the **consumer's** actual `AgentContext`, plus each reference's original
producer. Runtime never impersonates the producer by replacing the consumer's
principal or execution id. The host must verify original admission and current
permission, including authorized historical access and revocation, against its
trusted source. An origin supplied by an application is still only a claim until
that check succeeds. Unknown-source references fail before loader IO; a tool-result
reference with unknown producer fails closed instead of being treated as current
initial input. Current-version data can be reopened by the same version; no old
history is rewritten to invent missing provenance.

### Explicit host-local MCP file inputs

An optional `mcp_inputs` mapping on the selected reader enables real temporary
files for explicitly selected MCP arguments. Keys use exact formal selectors
from `mcp_tool_selector`; server wildcards are not accepted. A resolver receives
the actual consumer `AgentContext`, including the current tool identity and its
original admitted input view, plus an immutable detached copy of the stable
arguments. It returns only existing top-level string argument fields mapped to
admitted `ReferencedContent` values from that reader's source.

```python
from linktools.ai.spec import mcp_tool_selector

async def original_files(context, arguments):
    # Application-owned admission lookup, never a path supplied by the model.
    reference = await host.resolve_admitted_token(context, arguments["file"])
    return {"file": reference}

inputs = ReferencedInputsCapability(
    authorized_load_many=read_admitted_batch,
    mcp_inputs={mcp_tool_selector("pdf-reader", "inspect_pdf"): original_files},
)
```

The resolver selects inputs; it does not authorize reads or tool invocation.
The authorized reader still verifies original membership, MIME, immutable ref,
producer claims and current revocation. Runtime checks the run's existing
`PromptLimits` across all mapped sources before reading. Multiple readers cannot
replace the same field. Nested arguments, newly invented fields, credentials,
URLs and model-supplied filesystem paths are not implicit file mappings.

Only local stdio servers whose existing execution policy establishes the
`host-stdio` boundary support this projection. Remote HTTP/SSE and sandbox
processes without a proven host path namespace reject it before source IO.
This is not a remote upload or a new sandbox mount API.

Preparation follows the tool owner's authorization and completed-result replay
check but precedes actual leaf entry. Completed receipts are returned without
resolving, rereading or rematerializing files. Receipt digests, result processors
and retained model arguments use the original stable token; only the upstream
MCP invocation receives a physical path. Pre-entry resolution failures remain
pre-effect failures. Failure or cancellation after entry retains the existing
unknown-effect semantics and does not replay MCP to guess an outcome.

The existing `AssetMaterializer.materialize_bytes` verifies each exact ref and
creates private, non-executable files. The run's existing MCP resource scope
owns those paths through success, failure and cancellation. It first stops the
owned process tree and then removes the files; an unproven close cannot release
them early. Direct callers of `materialize_bytes` have the same responsibility
to stop all consumers before closing their materializer. Neither operation
creates Asset history, caches an authorization grant or adds persistent access.

## Discovery and edits

`list_files(path=".", include_glob="*")` lists direct children; `**` explicitly
allows recursion. `search_files(pattern, path=".", include_glob=None)` searches
text recursively, but uses the same glob rule for each candidate relative to path:
`*` does not cross `/`; `**` spans zero or more levels; `**/*.py` includes root
files. Existing hidden/ignored authorization semantics are retained. Enumeration
and search have coverage limits; truncated results are not a complete inventory.
Search uses the existing Python regular-expression semantics: the scan deadline
is cooperative, and a pathological individual regex match has no hard timeout.

`write_file(path, content, old_text=None, expected_hash=None)` creates/overwrites,
or uniquely replaces a nonempty exact old_text with content. Empty content is
valid; empty old_text and non-text content are not. Zero/multiple matches leave
the original untouched. No fuzzy matching, implicit replace-all, or mandatory
pre-read is added. An optional expected_hash compares complete original bytes;
a missing target with a supplied hash conflicts. Streaming edits use bounded
chunks and same-filesystem staging, still requiring O(N) IO and temporary disk.

## Tool selection and behavior contracts

* Workspace tools use behavior revision 1 for the current unpublished contract.
* `attach_files(paths=[...])` becomes `read_file(path=[...])`; explicit whole-text
  attachment becomes `read_file(path=..., as_file=True)`.
* `find_files("*.png")` becomes `list_files(include_glob="**/*.png")` for its old
  recursive basename intent. Old search `*.py` recursive intent likewise becomes
  `**/*.py`; directory prefixes must be rebased to the supplied path.
* Removed tool names are not aliases and are not automatically remapped in permission
  selectors. Use `write_file(path, content=new_text, old_text=old_text)` for exact
  replacement only where the caller already grants the broader write permission.
  Bounded host APIs include `read_text`, `inspect_file`, `list_files`, and `search_text`.
* Captured `attach_files` source/IDs and original messages are never rewritten.

## Extension example

`examples/skills/email-preview` converts a previously unsupported RFC 822 email
body through an explicit, bounded Python CLI. Its text and provenance output are
read by the same tools; no core email parser is added. Deploy the Skill/script
through the existing trusted Asset/Skill mechanism. The converter documents lost
headers, attachments and HTML layout; missing dependencies, malformed inputs,
permissions and timeout are real failures, not invitations to download tools.

Install `linktools-ai[magic]` and the platform's libmagic plus database through
normal deployment. No runtime tool installs these dependencies. Test the target
image: a Python binding alone does not prove the native database is available.
