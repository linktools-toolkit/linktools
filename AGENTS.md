# AGENTS.md

Repository-wide instructions for coding agents.

`Required Rules` are mandatory. `Guidance` is informational. When changing a package, read this file and that package's `AGENTS.md`; package rules may add stricter constraints but do not weaken repository rules.

## Required Rules

### Repository workflow

- Use `manage.py` as the repository entry point for install, check, build, verify, clean, and release gates. Do not add another task runner for the same responsibilities.
- Repository build/release helpers live under root `scripts/`; package directories must not add their own release-script trees.
- `check` is read-only; `verify` validates built artifacts. Do not publish or tag after either gate fails.

### Python

- `linktools-ai` requires Python >= 3.11; all other packages support Python >= 3.7.
- Every `.py` file starts with the standard shebang and UTF-8 header.
- Public functions and methods have parameter and return annotations. Use `Any` only for genuinely untyped values.
- In Python 3.7-compatible packages, quote annotations containing `|` or `[...]`. Annotation-only imports belong under `TYPE_CHECKING`; runtime-required names do not.

### Architecture

- Use public APIs across module/package boundaries. Do not access private state through reflection or another module's private members. Add a public operation when required and implement it across affected backends/Protocol implementations.
- Test code is exempt from the public-only boundary rule: tests may import or access private modules and members when needed to verify internal behavior, regression invariants, or implementation-specific failure modes. This repository-wide exception applies unless a package `AGENTS.md` explicitly opts tests out; production/runtime code is never exempt, and tests of public contracts should still prefer public APIs.
- Keep files, classes, and packages cohesive. Behavior that belongs to a class stays on the class; prefer `classmethod` over `staticmethod` when class ownership matters.
- `_`-prefixed modules are private and re-exported through the package surface. Externally addressed modules (entry points, dotted paths, directory scanning) remain public.
- Runtime dependencies must remain acyclic at module and package level; `TYPE_CHECKING`-only references are allowed.

### Custom tool and MCP contracts

These rules apply to repository-owned tools, MCP servers, and model-facing adapters. Consume public tools and external MCP servers through their published contracts; do not silently rewrite externally owned schemas.

- Use `snake_case` for owned tool and parameter names; name tools for the action and object. Use one name for each concept. Keep registration, the schema shown to the model, argument handling, receipts, and Agent/Skill examples aligned. Expose only the arguments available in the current stage.
- Describe purpose, parameter type and provenance, required and optional fields, defaults, and mutually exclusive choices. Define the origin, units, and frame of reference for positions, timestamps, offsets, or coordinates. Keep objects and lists native and describe what one item means. Use the existing text contract for natural-language tasks.
- Ask the model only for decisions or values it can obtain from a prior receipt. Bind identity, versions, and validation data in the host, and let the host restore pagination positions. For new SDK-owned model-visible references and cursors, reuse the existing short-ID convention: at most 12 characters after a prefix. Keep externally defined or already-published identifiers subject to their own contracts. Return only the result, coverage, and reusable arguments needed for the next call.
- In the actual model-visible error receipt, identify the field path or batch item (for example, `requests[1].material_ref`), the concrete cause, and the correction. Locate dynamic keys by a safe parent path or position. Never echo credentials, signed URLs, raw payloads, or stack traces in these errors. Preserve the tool's existing error channel and result structure.
- State whether a batch is processed item by item or as a whole. For independent items, report confirmed successes and locate failures. For whole-batch validation or atomic commits, explain which item caused rejection and why. When an external effect is uncertain, reconcile against authoritative state before deciding whether to retry.
- Validate only the input contract, permissions, and actual business invariants. Leave evidence selection and interpretation to the model. For changed contracts, verify registration, a minimal call, and affected failure paths through the actual runtime or MCP entry point, including the model-visible schema and actionable receipt. Verify continuation, partial success, and recovery where pagination, batching, or writes apply.

### Logging and comments

- Use `environ.get_logger(...)` or `environ.logger`; direct `logging.*` is reserved for the core logging manager and CLI root-logger setup.
- Log meaningful state transitions and decisions, not noise. Guard only expensive debug formatting with `if environ.debug:`.
- Comments explain real intent or constraints that naming cannot express. Do not add review/process/history narration, issue/PR references, boilerplate, or code restatement. Fix comments made stale by the current change, but avoid unrelated cleanup.

### Git commits

- Commit subjects use `type(scope)`, for example `fix(ai)`, `refactor(core)`, `feat(mobile)`, `docs(common)`, or `test(cntr)`.
- Keep subjects short and describe the actual change; avoid process-oriented subjects such as `cleanup`, `final fixes`, or `address review comments`.

## Guidance

### Packages

| Package | Responsibility | Commands |
| --- | --- | --- |
| `linktools/` | Core framework: CLI, environ, config, tool management | base |
| `linktools-common/` | Common tools | `ct-*` |
| `linktools-mobile/` | Android/iOS/Frida tools | `at-*`, `it-*` |
| `linktools-cntr/` | Docker / Docker Compose management | `ct-cntr` |
| `linktools-ai/` | AI agent runtime | - |

Each package lives under `{name}/src/linktools/`. Package entry points and capabilities are declared under `scripts:` in its `linktools.yml`. Project-specific repository gates currently live under `scripts/check/<project>/` when needed.

### Common commands

```bash
python manage.py install --editable
python manage.py check [package...]
python manage.py build [package...]
python manage.py verify [package...]
python manage.py clean [package...]
```
