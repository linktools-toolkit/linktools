# Context-owned capability assembly

The host assembles dependencies at the ownership boundary. Capabilities read
execution-varying dependencies from typed fields on the existing run context,
rather than copying reusable declarations to attach mutable run state.

- Keep stable declarations, resource ownership, and durable identity separate.
- Keep genuinely shared context access in `BaseCapability`; domain-specific
  behavior and lifecycle remain with their owners.
- Classify `bind` by behavior. Replace execution-time rebinding with context
  access; keep one-time composition where necessary and name it by its role.
- Migrate callers directly without legacy aliases or dual construction paths.

Verify concurrent execution isolation, standalone capability use where
supported, and reopen/recovery. Compare public tool schemas, persisted
identities, and hot-path I/O against the corresponding baseline.
