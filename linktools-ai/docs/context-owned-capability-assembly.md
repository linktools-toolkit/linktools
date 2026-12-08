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
