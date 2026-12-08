# Context-owned capability assembly

The host assembles dependencies at the ownership boundary. Capabilities read
execution-varying dependencies through `AgentContext.services`, rather than
copying reusable declarations or adding capability-specific context fields.

A capability declares its own `ServiceKey[T]`. The host supplies the value with
`AgentServices().with_service(key, value)` only for the relevant execution.
Re-registering the same key raises `CAPABILITY_CONFLICT`; key names are only
diagnostic, so independently declared keys with the same name stay isolated.
`BaseCapability.require_service(ctx, key)` resolves a required service without
creating it or taking over its lifecycle. New services do not change the context
class or the base capability.

- Keep stable declarations, resource ownership, and durable identity separate.
- Keep genuinely shared context access in `BaseCapability`; domain-specific
  behavior and lifecycle remain with their owners.
- Classify `bind` by behavior. Replace execution-time rebinding with context
  access; keep one-time composition where necessary and name it by its role.
- Migrate callers directly without legacy aliases or dual construction paths.

Verify concurrent execution isolation, standalone capability use where
supported, and reopen/recovery. Compare public tool schemas, persisted
identities, and hot-path I/O against the corresponding baseline.

## Trace access boundary

The Trace service map holds the handles for the active execution.
`TraceCapability.for_context(ctx)` resolves the selected declaration in ordinary
tools and native Pydantic AI hooks without storing a Trace field on
`AgentContext`. Ordinary access needs a bound tool call; native access checks
the registered capability. A registered staged handle cannot flush until its
publication dependency is available. Execution facts such as the original input, memory
scope, and admitted capability references are not service registrations.

## Retiring tools

Check the actual model-visible tool registry and runtime dispatch, not just
matching names. For a confirmed retired tool, remove its registration and
unused implementation, authoring and prompt references, documentation, and
obsolete test fixtures together. Keep active tools with similar names and
existing read-only historical replay behavior where it still has consumers.
Verify the current model-facing schema as well as dispatch and historical
reads when applicable.
