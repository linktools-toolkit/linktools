#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned leaf boundary for LinkTools toolsets."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from copy import copy
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, TYPE_CHECKING

from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    SkipToolExecution,
)
from pydantic_ai.messages import InstructionPart, ToolCallPart
from pydantic_ai.tools import RunContext as PydanticRunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool

from ..capability import (
    AgentContext,
    ToolCallIdentity,
    ToolClass,
    ToolEffectPolicy,
    is_tool_class,
    is_tool_effect_policy,
    ToolCallFailed,
    ToolCallRetry,
    ToolResultsCapability,
    tool_class_from_metadata,
    tool_effect_policy_from_metadata,
    tool_path_fields_from_metadata,
)
from ..core import ToolEffects, canonical_sha256, normalize_json_value
from ..errors import AIError, ErrorCode
from ..observe import Observation
from ..spec import CapabilityRef
from ..workspace import SupportsFileTools, ToolPermissionPolicy
from ._handoff import ToolEntryStopped, execution_handoff_scope
from ._budget import RunBudgetContext
from ..model.messages import bind_tool_return_attachments, seal_attachment_completion, split_attachment_completion
from ._harness import bind_tool_reference_origins
from ._tool import (
    RuntimeToolOperationBridge, TOOL_CAPABILITY_REF_METADATA_KEY, ToolOperationBridge, ToolOperationDecision, tool_capability_ref,
)
from ._tool_metrics import (
    TOOL_METRICS_MANAGED_METADATA_KEY,
    ToolMetricContext,
)


if TYPE_CHECKING:
    from ..capability import RunCallbacks


class RepositoryInstructionBoundary(Protocol):
    def render_initial(self) -> str: ...

    def render_overlay(self) -> str: ...

    async def check(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
        path_fields: tuple[str, ...],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ManagedToolDescriptor:
    effect_owner: Literal["none", "tool_operation"]
    effect_policy: ToolEffectPolicy
    tool_class: ToolClass
    workspace_path_fields: tuple[str, ...] = ()
    capability_ref: CapabilityRef | None = None
    requires_approval: bool = False

    def __post_init__(self) -> None:
        if self.effect_owner not in {"none", "tool_operation"}:
            raise ValueError("effect owner is invalid")
        if not is_tool_effect_policy(self.effect_policy):
            raise ValueError("effect policy is invalid")
        if not is_tool_class(self.tool_class):
            raise ValueError("tool class is invalid")
        if any(
            not isinstance(field, str) or not field
            for field in self.workspace_path_fields
        ):
            raise ValueError("workspace path fields must be non-empty strings")
        if len(self.workspace_path_fields) != len(set(self.workspace_path_fields)):
            raise ValueError("workspace path fields must be unique")
        if self.effect_owner == "none" and self.effect_policy != "none":
            raise ValueError("effect-free tools must use effect_policy=none")
        if self.effect_owner == "tool_operation" and self.effect_policy == "none":
            raise ValueError("tool-operation tools require an effect policy")


def managed_tool_descriptor_from_metadata(
    metadata: Mapping[str, object] | None,
) -> ManagedToolDescriptor:
    """Build a leaf descriptor from one validated Tool metadata declaration."""
    effect_policy = tool_effect_policy_from_metadata(metadata, require=True)
    tool_class = tool_class_from_metadata(metadata)
    path_fields = tool_path_fields_from_metadata(metadata)
    if effect_policy is None or tool_class is None:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    if tool_class == "business" and path_fields:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    return ManagedToolDescriptor(
        effect_owner="none" if effect_policy == "none" else "tool_operation",
        effect_policy=effect_policy,
        tool_class=tool_class,
        workspace_path_fields=path_fields,
    )


@dataclass(kw_only=True)
class _BoundaryTool(ToolsetTool[AgentContext[object]]):
    boundary: "BoundaryToolset"
    source_toolset: AbstractToolset[AgentContext[object]]
    source_tool: ToolsetTool[AgentContext[object]]
    descriptor: ManagedToolDescriptor


def require_tool_effects(
    restriction: ToolEffects, *, kind: str, effect_policy: ToolEffectPolicy | None,
) -> None:
    """Authorize a current declaration without retaining its directory."""
    if restriction == "deny":
        raise AIError(ErrorCode.EVALUATION_INCOMPATIBLE, "target tools require explicit effect policy")
    if restriction == "read_only" and (kind == "mcp" or effect_policy != "none"):
        raise AIError(ErrorCode.EVALUATION_INCOMPATIBLE, "tool contract does not establish read-only effects")


_ClaimedLeaf = Callable[
    [ToolOperationDecision, ToolCallPart, dict[str, Any], PydanticRunContext[AgentContext[object]]],
    Awaitable[Any],
]


class _NativeDelegateInterruption(AIError):
    """A typed failure from the exact claimed native delegate, not an ordinary tool."""

    def __init__(self, error: AIError, call_id: str) -> None:
        super().__init__(error.code, str(error), operation_id=error.operation_id, safe_details=error.safe_details)
        self.call_id = call_id


class BoundaryToolset(AbstractToolset[AgentContext[object]]):
    """Apply workspace policy and effect durability at the final leaf call."""

    def __init__(
        self,
        toolsets: Sequence[AbstractToolset[AgentContext[object]]],
        descriptors: Mapping[str, ManagedToolDescriptor],
        *,
        id: str,
        descriptor: ManagedToolDescriptor | Callable[[Mapping[str, object] | None], ManagedToolDescriptor] | None = None,
        permission_policy: ToolPermissionPolicy | None = None,
        tool_effects: ToolEffects = "live",
        workspace_backend: SupportsFileTools | None = None,
        tool_operations: ToolOperationBridge | None = None,
        tool_metrics: ToolMetricContext | None = None,
        budget: RunBudgetContext | None = None,
        repository_boundary: RepositoryInstructionBoundary | None = None,
        result_callbacks: RunCallbacks | None = None,
        claimed_leaves: Mapping[str, _ClaimedLeaf] | None = None,
        prepare_arguments: Callable[
            [str, dict[str, Any], PydanticRunContext[AgentContext[object]], ToolsetTool[AgentContext[object]]],
            Awaitable[dict[str, Any]],
        ] | None = None,
    ) -> None:
        if not isinstance(id, str) or not id:
            raise ValueError("toolset id must be non-empty")
        self._toolsets = tuple(toolsets)
        self._descriptors = dict(descriptors)
        self._descriptor = descriptor
        self._id = id
        self._permission_policy = permission_policy
        self._tool_effects = tool_effects
        self._workspace_backend = workspace_backend
        self._tool_operations = tool_operations
        self._tool_metrics = tool_metrics
        self._budget = budget
        self._repository_boundary = repository_boundary
        self._result_callbacks = result_callbacks
        self._claimed_leaves = {} if claimed_leaves is None else dict(claimed_leaves)
        self._prepare_arguments = prepare_arguments
        self._exit_stack: AsyncExitStack | None = None

    @property
    def id(self) -> str:
        return self._id

    async def for_run(self, ctx: PydanticRunContext[AgentContext[object]]) -> "BoundaryToolset":
        bound = copy(self)
        bound._toolsets = tuple([await toolset.for_run(ctx) for toolset in self._toolsets])
        bound._exit_stack = None
        return bound

    async def for_run_step(self, ctx: PydanticRunContext[AgentContext[object]]) -> "BoundaryToolset":
        self._toolsets = tuple([await toolset.for_run_step(ctx) for toolset in self._toolsets])
        return self

    async def __aenter__(self) -> "BoundaryToolset":
        async with AsyncExitStack() as stack:
            for toolset in self._toolsets:
                await stack.enter_async_context(toolset)
            self._exit_stack = stack.pop_all()
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        if self._exit_stack is None:
            return None
        exit_stack = self._exit_stack
        self._exit_stack = None
        return await exit_stack.__aexit__(*args)

    async def get_instructions(
        self,
        ctx: PydanticRunContext[AgentContext[object]],
    ) -> Sequence[str | InstructionPart] | None:
        values: list[str | InstructionPart] = []
        for toolset in self._toolsets:
            value = await toolset.get_instructions(ctx)
            if value is None:
                continue
            if isinstance(value, (str, InstructionPart)):
                values.append(value)
            else:
                values.extend(value)
        return values or None

    async def get_tools(
        self,
        ctx: PydanticRunContext[AgentContext[object]],
    ) -> dict[str, ToolsetTool[AgentContext[object]]]:
        result: dict[str, ToolsetTool[AgentContext[object]]] = {}
        for toolset in self._toolsets:
            raw_tools = await toolset.get_tools(ctx)
            for name, raw_tool in raw_tools.items():
                if name in result:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
                if callable(self._descriptor):
                    descriptor = self._descriptor(raw_tool.tool_def.metadata)
                else:
                    descriptor = self._descriptors.get(name, self._descriptor)
                if descriptor is None:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
                metadata = dict(raw_tool.tool_def.metadata or {})
                metadata[TOOL_METRICS_MANAGED_METADATA_KEY] = True
                reference = descriptor.capability_ref
                metadata.pop(TOOL_CAPABILITY_REF_METADATA_KEY, None)
                if reference is not None:
                    metadata[TOOL_CAPABILITY_REF_METADATA_KEY] = reference.to_payload()
                result[name] = _BoundaryTool(
                    boundary=self,
                    source_toolset=toolset,
                    source_tool=raw_tool,
                    descriptor=descriptor,
                    toolset=self,
                    tool_def=replace(raw_tool.tool_def, metadata=metadata),
                    max_retries=raw_tool.max_retries,
                    args_validator=raw_tool.args_validator,
                    args_validator_func=raw_tool.args_validator_func,
                )
        return result

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: PydanticRunContext[AgentContext[object]],
        tool: ToolsetTool[AgentContext[object]],
    ) -> Any:
        scope = execution_handoff_scope.get()
        if scope is None:
            return await self._call_tool(name, tool_args, ctx, tool)
        return await scope.call_tool(lambda: self._call_tool(name, tool_args, ctx, tool))

    async def _call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: PydanticRunContext[AgentContext[object]],
        tool: ToolsetTool[AgentContext[object]],
    ) -> Any:
        if not isinstance(tool_args, dict):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        bridge = self._tool_operations
        split_approved = (
            bridge.require_split_tool_approval(
                call_id=ctx.tool_call_id, name=name, tool_def=tool.tool_def, approved=ctx.tool_call_approved,
            )
            if isinstance(bridge, RuntimeToolOperationBridge) else None
        )
        callbacks = self._result_callbacks
        processors = () if callbacks is None else callbacks.tool_results(ctx.tool_call_id)
        guards = () if callbacks is None else callbacks.tool_calls(ctx.tool_call_id)
        if not isinstance(tool, _BoundaryTool) or tool.boundary is not self or tool.tool_def.name != name:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        descriptor = tool.descriptor
        path_fields = descriptor.workspace_path_fields
        raw_toolset, raw_tool = tool.source_toolset, tool.source_tool
        call_id = ctx.tool_call_id
        if not isinstance(call_id, str) or not call_id:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        raw_call = ToolCallPart(name, args=tool_args, tool_call_id=call_id)
        try:
            final_args = await self._canonicalize_args(tool_args, path_fields)
        except AIError as error:
            if descriptor.tool_class in {
                "filesystem.read",
                "filesystem.write",
                "shell",
            } and error.code in {
                ErrorCode.REQUEST_FIELD_INVALID,
                ErrorCode.STORAGE_NOT_FOUND,
                ErrorCode.AUTHORIZATION_DENIED,
                ErrorCode.TOOL_ARGUMENTS_TOO_LARGE,
            }:
                if error.code is ErrorCode.STORAGE_NOT_FOUND:
                    message = (
                        "The requested workspace path does not exist, or its parent "
                        "directory is missing. Correct the path and retry."
                    )
                elif error.code is ErrorCode.AUTHORIZATION_DENIED:
                    message = (
                        "The requested workspace path or command is not allowed. "
                        "Choose an allowed target or command and retry."
                    )
                elif error.code is ErrorCode.TOOL_ARGUMENTS_TOO_LARGE:
                    message = (
                        "The workspace tool arguments are too large. Use a smaller "
                        "request and retry."
                    )
                else:
                    message = (
                        "The workspace tool arguments or target are invalid. "
                        "Correct them and retry."
                    )
                signal = ToolCallRetry(message)
                await self._record_pre_effect_error(
                    raw_call,
                    tool.tool_def,
                    signal,
                )
                raise signal from error
            await self._record_pre_effect_error(
                raw_call,
                tool.tool_def,
                error,
            )
            raise
        call = ToolCallPart(name, args=final_args, tool_call_id=call_id)
        replay_safe = descriptor.effect_policy == "replay_safe"
        try:
            await self._authorize(name, descriptor, final_args, approved=ctx.tool_call_approved)
            if self._repository_boundary is not None:
                await self._repository_boundary.check(
                    tool_name=name,
                    tool_call_id=call_id,
                    arguments=final_args,
                    path_fields=path_fields,
                )
        except (ApprovalRequired, CallDeferred):
            if isinstance(bridge, RuntimeToolOperationBridge):
                await bridge.defer_before_effect(
                    call, final_args, replay_safe=replay_safe, capability_ref=descriptor.capability_ref,
                )
            raise
        except Exception as error:
            await self._record_pre_effect_error(
                call,
                tool.tool_def,
                error,
            )
            raise
        decision = None
        prior_call = bridge is not None and descriptor.effect_owner == "none" and bool(
            await bridge.existing_call_ids((call_id,))
        )
        recorded = isinstance(bridge, RuntimeToolOperationBridge) and bridge.records_tool(descriptor.capability_ref)
        if split_approved is not None or descriptor.effect_owner != "none" or prior_call or recorded:
            if bridge is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            decision = await bridge.begin(
                ctx, call, tool.tool_def, final_args, replay_safe,
                capability_ref=descriptor.capability_ref,
            )

        claimed_leaf = self._claimed_leaves.get(name)
        physical_args: dict[str, Any] | None = None

        async def prepare() -> None:
            nonlocal physical_args
            if self._prepare_arguments is not None:
                physical_args = await self._prepare_arguments(name, final_args, ctx, raw_tool)

        async def prepare_call() -> None:
            assert callbacks is not None
            await callbacks.prepare_tool_call(guards, ctx.deps, tool.tool_def, final_args)

        async def invoke(args: dict[str, Any]) -> Any:
            if claimed_leaf is None:
                try:
                    result = await raw_toolset.call_tool(
                        name, args if physical_args is None else physical_args, ctx, raw_tool,
                    )
                except ApprovalRequired:
                    # An effect-free Python tool may ask for approval itself.
                    # Park its validated input, without inventing an effect claim.
                    if (descriptor.effect_owner == "none" and decision is None
                            and isinstance(bridge, RuntimeToolOperationBridge)):
                        await bridge.defer_before_effect(
                            call, final_args, replay_safe=replay_safe, capability_ref=descriptor.capability_ref,
                        )
                    raise
            else:
                # Checked before entering: never invoke a native child for a
                # cached result, a staged split operation, or an unmanaged leaf.
                assert decision is not None
                result = await claimed_leaf(decision, call, args, ctx)
            result, attachment_completion = split_attachment_completion(result)
            if processors:
                if decision is None:
                    # Give projections the existing file occurrence to preserve;
                    # equal bytes alone do not identify a particular occurrence.
                    result = bind_tool_return_attachments(name, call_id, result)
                projection_context = ctx.deps
                if ctx.run_id is not None and ctx.tool_call_id is not None and ctx.tool_name is not None:
                    projection_context = ctx.deps.with_tool_call(ToolCallIdentity.from_context(ctx), ctx.messages)
                result = await ToolResultsCapability.process_results(
                    processors, projection_context, tool.tool_def, args, result,
                )
                result, projected_completion = split_attachment_completion(result)
                attachment_completion = projected_completion or attachment_completion
            if attachment_completion is not None:
                result = seal_attachment_completion(
                    result, attachment_completion, execution_id=ctx.deps.execution_id,
                    tool_call_id=call_id, tool_name=name,
                )
            return bind_tool_reference_origins(ctx, result)

        if decision is None:
            if claimed_leaf is not None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            if self._budget is not None:
                await self._budget.admit_tool(call_id)
            if bridge is not None and descriptor.effect_owner != "none":
                await bridge.require_active()
            await prepare()
            result = await self._invoke(
                call,
                tool.tool_def,
                final_args,
                invoke,
                before_call=prepare_call if guards else None,
            )
            if bridge is not None and descriptor.effect_owner != "none":
                await bridge.require_active()
            return bind_tool_return_attachments(name, call_id, result)
        assert bridge is not None
        if decision.cached_error is not None:
            raise decision.cached_error
        if decision.has_cached_result:
            return decision.cached_result
        observation: Observation | None = None

        def capture(value: Observation) -> None:
            nonlocal observation
            observation = value

        async def unknown_after_leaf(error: BaseException) -> None:
            await bridge.unknown(decision, error)
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={
                    "phase": "tool_effect_settlement",
                    "reason": "tool_started_without_confirmed_outcome",
                    "operation_id": decision.operation_id,
                    "exception_type": type(error).__name__,
                },
            ) from error

        entered = False

        async def invoke_and_settle() -> Any:
            def entering() -> None:
                nonlocal entered
                entered = True
            try:
                # A budget receipt accounts for usage, not fresh permission to
                # enter a leaf after a suspending admission observes cancellation.
                result = await self._invoke(
                    call, tool.tool_def, final_args, invoke, capture=capture,
                    preflight=(bridge.require_fresh_control
                               if split_approved is not None or self._budget is not None else None),
                    before_call=prepare_call if guards else None,
                    entering=entering,
                )
            except (
                ApprovalRequired,
                CallDeferred,
            ) as error:
                if not entered:
                    await bridge.defer(decision)
                    raise
                if not replay_safe:
                    await unknown_after_leaf(error)
                cancelled = await bridge.defer(decision)
                if cancelled:
                    raise asyncio.CancelledError
                raise
            except (ToolCallRetry, ToolCallFailed) as error:
                if not entered:
                    await bridge.defer(decision)
                    raise
                cancelled = await bridge.fail(decision, error)
                if cancelled:
                    raise asyncio.CancelledError
                raise
            except SkipToolExecution as error:
                if not entered:
                    await bridge.defer(decision)
                    raise
                if not replay_safe:
                    await unknown_after_leaf(error)
                error.result = bind_tool_reference_origins(ctx, error.result)
                cancelled = await bridge.complete(replace(decision, record_result=False), error.result)
                if cancelled:
                    raise asyncio.CancelledError
                raise
            except asyncio.CancelledError as error:
                if not entered or isinstance(error, ToolEntryStopped):
                    await bridge.defer(decision)
                else:
                    await bridge.unknown(decision, error)
                raise
            except BaseException as error:
                if not entered:
                    await bridge.defer(decision)
                    raise
                await unknown_after_leaf(error)
                raise AssertionError("unreachable")
            # Retain the actual outcome at its selected boundary before propagating cancellation or turn loss.
            cancelled = await bridge.complete(decision, result)
            if cancelled:
                raise asyncio.CancelledError
            return result

        try:
            try:
                if claimed_leaf is not None and (decision.staged or decision.replay_safe):
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                if self._budget is not None and not decision.budget_admitted:
                    await self._budget.admit_tool(
                        call_id, operation_id=decision.operation_id, fence=decision.fence,
                    )
                # Input preparation is read-only and occurs before leaf entry.
                # Completed-operation replay above neither reads nor stages files.
                await prepare()
                # Admission may suspend. Observe durable cancellation and
                # producer loss after them; _invoke checks the scope at leaf entry.
                await bridge.require_active()
            except BaseException:
                await bridge.defer(decision)
                raise
            try:
                return await invoke_and_settle()
            except AIError as error:
                if entered and claimed_leaf is not None and error.code in {
                    ErrorCode.EXECUTION_CANCELLED, ErrorCode.STORAGE_CONFLICT, ErrorCode.TOOL_EFFECT_UNKNOWN,
                }:
                    raise _NativeDelegateInterruption(error, call_id) from error
                raise
        finally:
            if observation is not None and self._tool_metrics is not None:
                await self._tool_metrics.record(observation)

    async def _invoke(
        self,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: Any,
        *,
        capture: Callable[[Observation], None] | None = None,
        preflight: Callable[[], Awaitable[None]] | None = None,
        before_call: Callable[[], Awaitable[None]] | None = None,
        entering: Callable[[], None] | None = None,
    ) -> Any:
        scope = execution_handoff_scope.get()
        if scope is not None:
            scope.require_accepting()
        async def enter_leaf(arguments: dict[str, Any]) -> Any:
            if before_call is not None:
                await before_call()
            if preflight is not None:
                await preflight()
            if scope is not None:
                scope.require_accepting()
            if entering is not None:
                entering()
            try:
                return await handler(arguments)
            except SkipToolExecution as error:
                # A synthetic outcome is not an executed tool's acknowledgement.
                error.result, _ = split_attachment_completion(error.result)
                raise

        if self._tool_metrics is None:
            return await enter_leaf(args)
        return await self._tool_metrics.execute(
            call=call,
            tool_def=tool_def,
            args=args,
            handler=enter_leaf,
            suppress_cancel=lambda: False,
            capture=capture,
        )

    async def _record_pre_effect_error(
        self,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        error: BaseException,
    ) -> None:
        if self._tool_metrics is None or not isinstance(error, Exception):
            return
        if isinstance(error, (ApprovalRequired, CallDeferred, SkipToolExecution)):
            return
        await self._tool_metrics.record_error(
            call=call,
            tool_def=tool_def,
            error=error,
        )

    async def _authorize(
        self,
        name: str,
        descriptor: ManagedToolDescriptor,
        args: dict[str, Any],
        *,
        approved: bool,
    ) -> None:
        require_tool_effects(
            self._tool_effects,
            kind="tool" if descriptor.capability_ref is None else descriptor.capability_ref.kind,
            effect_policy=descriptor.effect_policy,
        )
        if descriptor.requires_approval and not approved:
            raise ApprovalRequired()
        policy = self._permission_policy
        if policy is None or (
            not descriptor.tool_class.startswith("filesystem")
            and descriptor.tool_class != "shell"
        ):
            return
        try:
            decision = policy.decide(tool_name=name, tool_class=descriptor.tool_class)
        except (TypeError, ValueError) as error:
            raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT) from error
        if decision == "deny":
            raise ToolCallFailed(
                "Workspace policy does not allow this tool in the current run. "
                "Repeating the same call will not change the policy; use an allowed "
                "tool or another approach."
            )
        if decision == "ask" and not approved:
            raise ApprovalRequired(
                metadata={
                    "linktools": {
                        "kind": "workspace_approval",
                        "version": 1,
                        "canonical_args": normalize_json_value(args),
                        "arguments_digest": canonical_sha256(
                            normalize_json_value(args)
                        ),
                    }
                }
            )

    async def _canonicalize_args(
        self,
        args: dict[str, Any],
        path_fields: tuple[str, ...],
    ) -> dict[str, Any]:
        if not path_fields:
            return dict(args)
        session = self._workspace_backend
        if session is None:
            raise AIError(ErrorCode.SANDBOX_SESSION_CLOSED)
        result = dict(args)
        for field in path_fields:
            if field not in result:
                continue
            value = result[field]
            if isinstance(value, str):
                result[field] = await session.canonicalize_path(value)
            elif isinstance(value, tuple):
                canonical_values = []
                for item in value:
                    canonical_values.append(await session.canonicalize_path(item))
                result[field] = tuple(canonical_values)
            elif isinstance(value, list):
                canonical_values = []
                for item in value:
                    canonical_values.append(await session.canonicalize_path(item))
                result[field] = canonical_values
            else:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        return result

__all__ = [
    "TOOL_CAPABILITY_REF_METADATA_KEY",
    "tool_capability_ref",
    "ManagedToolDescriptor",
    "managed_tool_descriptor_from_metadata",
    "require_tool_effects",
    "RepositoryInstructionBoundary",
    "BoundaryToolset",
]
