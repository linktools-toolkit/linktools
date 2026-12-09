# Typed subagent delegation

An agent can declare an `input_schema` in its `AGENT.md` frontmatter in addition to the existing `output_schema`. When selected as a subagent, it is exposed as a dedicated tool named `delegate_task__<subagent_id>`. The caller supplies a natural-language `task` and the schema properties as top-level arguments; the tool name identifies the child. A configured child is not callable through the generic `delegate_task`. Unconfigured children retain the generic interface.

The SDK validates the input against the selected child contract before starting the child. The child receives the task and its structured input separately. The existing output schema validates the formal output; execution status, errors, and configured recorded data keep their existing meanings. Tool registration does not grant permissions.

The initial implementation must verify argument correction, selection and tool-name collisions, child output and recorded data, and durable input identity across recovery.
