# Typed subagent delegation

An agent can declare an `input_schema` in its `AGENT.md` frontmatter in addition to the existing `output_schema`. When selected as a subagent, it is exposed as a dedicated tool named `delegate_task__<subagent_id>`. The caller supplies a natural-language `task` and the schema properties as top-level arguments; the tool name identifies the child. A configured child is not callable through the generic `delegate_task`. Unconfigured children retain the generic interface.

The SDK validates the input against the selected child contract before starting the child. The child receives the task and its structured input separately. The existing output schema validates the formal output; execution status, errors, and configured recorded data keep their existing meanings. Tool registration does not grant permissions.

The initial implementation must verify argument correction, selection and tool-name collisions, child output and recorded data, and durable input identity across recovery.

## Add a typed subagent

Register the child model (`example_child` below) in the host, then place this
file at `example_reader/AGENT.md` in the agent asset source:

```markdown
---
model: example_child
description: Review a sample record.
allow_subagents: []
allow_tools: []
allow_skills: []
input_schema:
  type: object
  properties:
    record_id: {type: string, description: Source record to review.}
  required: [record_id]
output_schema:
  type: object
  properties:
    summary: {type: string}
  required: [summary]
  additionalProperties: false
---
Review the given record.
```

In the parent's agent configuration, include `example_reader` in
`allow_subagents`. The parent model calls:

```text
delegate_task__example_reader(task="Review this record", record_id="sample")
```

Do not pass an `id` or wrap `record_id` in another object. The parent receives
a delegation receipt; on success the receipt's `output` field contains the validated object
(e.g. `{"summary":"reviewed"}`). If a different child
does not declare `input_schema`, the parent calls
`delegate_task(id="<child_id>", task="...")` instead. Both entrypoints still
apply the host's authorization.
