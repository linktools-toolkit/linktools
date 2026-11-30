#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize compiler-selected MCP servers as Runtime capabilities."""

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NoReturn, TYPE_CHECKING

import anyio

from linktools.core import environ
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import (
    AbstractToolset,
    ToolsetTool,
    WrapperToolset,
)
from pydantic_ai.tools import RunContext as PydanticRunContext

from ..capability import (
    AgentContext,
    ReferencedInputsCapability,
    ToolCallIdentity,
    TOOL_MCP_SELECTOR_METADATA_KEY,
    ToolEffectPolicy,
    tool_metadata,
    validate_resource_path,
    validate_resource_tree,
)
from ..capability.mcp import MCPToolset
from ..asset import AssetMaterializer, AssetStoreReader, AssetVersionRef
from ..core import JsonValue, PromptLimits, ToolEffects, canonical_sha256
from ..model import ReferencedContent
from ..errors import AIError, ErrorCode
from ..spec import (
    MCPServerSpec,
    CapabilityRef,
    mcp_server_name_token,
    mcp_tool_selector,
    parse_mcp_tool_selector,
)

from ..workspace import (
    WorkspaceResource,
    WorkspaceResourcePath,
    SupportsStdio,
)
from ._budget import RunBudgetContext
from ._tool import ToolOperationBridge
from ._tool_boundary import (
    BoundaryToolset,
    ManagedToolDescriptor,
    managed_tool_descriptor_from_metadata,
)
from ._tool_metrics import ToolMetricContext
from ._mcp_transport import _create_mcp_transport
from ._tool_response_fixture import _FixtureToolset, _ToolResponseManifest

if TYPE_CHECKING:
    from pydantic_ai.workspaces import WorkspaceBackend
    from ..capability import RunCallbacks

_logger = environ.get_logger("ai.runtime.mcp")
_MCP_TOOL_METADATA = tool_metadata(
    effect_policy="replay_safe",
    tool_class="mcp",
)


def _mcp_tool_metadata(
    base: Mapping[str, object] | None, *, effect_policy: ToolEffectPolicy | None = None,
) -> dict[str, object]:
    return tool_metadata(base={**_MCP_TOOL_METADATA, **(base or {})},
                         tool_class="mcp", effect_policy=effect_policy)


@dataclass(frozen=True, slots=True)
class _MCPBinding:
    versions: "tuple[AssetVersionRef, ...] | None"
    asset_source_id: "str | None"
    execution_policy: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _MCPProjection:
    server_id: str
    args: tuple[str | WorkspaceResourcePath, ...]
    resources: tuple[WorkspaceResource, ...]
    resource_root: str | None = None


@dataclass(kw_only=True)
class _MCPModelTool(ToolsetTool[object]):
    projection: "_MCPModelToolset"
    source_tool: ToolsetTool[object]
    upstream_name: str


class _MCPModelToolset(WrapperToolset[object]):
    """Apply stable model names while routing calls to original MCP names."""

    def __init__(
        self,
        wrapped: AbstractToolset[object],
        server_id: str,
        allowed_tools: frozenset[str] | None,
        required_tools: frozenset[str] = frozenset(),
        *, effect_policy: ToolEffectPolicy | None = None,
        input_callbacks: "RunCallbacks | None" = None,
        materializer: AssetMaterializer | None = None,
        local_input_paths: bool = False,
        input_limits: PromptLimits = PromptLimits(),
    ) -> None:
        super().__init__(wrapped)
        self._server_id = server_id
        self._allowed_tools = allowed_tools
        self._required_tools = required_tools
        self._effect_policy = effect_policy
        self._input_callbacks = input_callbacks
        self._materializer = materializer
        self._local_input_paths = local_input_paths
        self._input_limits = input_limits

    async def get_tools(
        self,
        ctx: PydanticRunContext[object],
    ) -> dict[str, ToolsetTool[object]]:
        tools = await self.wrapped.get_tools(ctx)
        upstream_names = tuple(tool.tool_def.name for tool in tools.values())
        if len(upstream_names) != len(set(upstream_names)):
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        available = frozenset(upstream_names)
        if (
            self._allowed_tools is not None
            and not self._allowed_tools.issubset(available)
        ) or not self._required_tools.issubset(available):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        result: dict[str, ToolsetTool[object]] = {}
        for tool in tools.values():
            upstream_name = tool.tool_def.name
            if (
                self._allowed_tools is not None
                and upstream_name not in self._allowed_tools
            ):
                continue
            model_name = _model_tool_name(self._server_id, upstream_name)
            if model_name in result:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            identity = json.dumps(
                {"server_id": self._server_id, "tool_name": upstream_name},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            description = tool.tool_def.description or ""
            description = f"[MCP identity: {identity}]\n{description}"
            result[model_name] = _MCPModelTool(
                projection=self, source_tool=tool, upstream_name=upstream_name,
                toolset=self, max_retries=tool.max_retries,
                args_validator=tool.args_validator, args_validator_func=tool.args_validator_func,
                tool_def=replace(
                    tool.tool_def,
                    name=model_name,
                    description=description,
                    metadata={
                        **_mcp_tool_metadata(tool.tool_def.metadata, effect_policy=self._effect_policy),
                        TOOL_MCP_SELECTOR_METADATA_KEY: mcp_tool_selector(self._server_id, upstream_name),
                    },
                ),
            )
        return result

    async def prepare_arguments(
        self, name: str, arguments: dict[str, Any], ctx: PydanticRunContext[AgentContext[object]],
        tool: ToolsetTool[object],
    ) -> dict[str, Any]:
        """Stage explicit admitted inputs without changing durable tool arguments."""
        if (not isinstance(tool, _MCPModelTool) or tool.projection is not self
                or name != tool.tool_def.name):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        sources = {} if self._input_callbacks is None else self._input_callbacks.referenced_inputs()
        selector = mcp_tool_selector(self._server_id, tool.upstream_name)
        selected = [(source, reader) for source, reader in sources.items() if reader.has_mcp_inputs(selector)]
        if not selected:
            return arguments
        if not self._local_input_paths or self._materializer is None:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, retryable=False,
                          safe_details={"reason": "mcp_local_inputs_unavailable", "selector": selector})
        context = replace(ctx.deps, tool_call=ToolCallIdentity.from_context(ctx))
        fields: dict[str, ReferencedContent] = {}
        for source, reader in selected:
            resolved = await reader.resolve_mcp_inputs(context, selector, arguments)
            for field, content in resolved.items():
                if field in fields:
                    raise AIError(ErrorCode.CAPABILITY_CONFLICT, retryable=False,
                                  safe_details={"reason": "mcp_input_field_conflict"})
                if content.source != source:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, retryable=False,
                                  safe_details={"reason": "referenced_input_source_mismatch"})
                fields[field] = content
        if not fields:
            return arguments
        contents = tuple(fields.values())
        if (len(contents) > self._input_limits.max_binary_input_parts
                or sum(content.ref.size for content in contents) > self._input_limits.max_binary_input_bytes):
            raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE, retryable=False)
        values = await ReferencedInputsCapability.load_selected(context, contents, sources)
        paths = tuple(f"input-{index}" for index in range(len(contents)))
        projection = await self._materializer.materialize_bytes({
            path: (content.ref, data)
            for path, content, data in zip(paths, contents, values, strict=True)
        })
        physical = dict(arguments)
        for field, path in zip(fields, paths, strict=True):
            physical[field] = str(projection.files[path])
        return physical

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: PydanticRunContext[object],
        tool: ToolsetTool[object],
    ) -> Any:
        if (not isinstance(tool, _MCPModelTool) or tool.projection is not self
                or name != tool.tool_def.name
                or name != _model_tool_name(self._server_id, tool.upstream_name)
                or (self._allowed_tools is not None and tool.upstream_name not in self._allowed_tools)):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        upstream_name = tool.upstream_name
        upstream_tool = tool.source_tool
        upstream_context = replace(ctx, tool_name=upstream_name)
        return await self.wrapped.call_tool(
            upstream_name,
            tool_args,
            upstream_context,
            upstream_tool,
        )


class _MCPCapability(AbstractCapability[AgentContext[object]]):
    def __init__(
        self,
        capability_id: str,
        toolset: AbstractToolset[AgentContext[object]],
        owned_toolset: MCPToolset | None,
    ) -> None:
        self.id = capability_id
        self._toolset = toolset
        self._owned_toolset: MCPToolset | None = owned_toolset

    def get_toolset(self) -> AbstractToolset[AgentContext[object]]:
        return self._toolset

    async def close_resources(self) -> None:
        toolset = self._owned_toolset
        if toolset is not None:
            await toolset.close_resources()
            self._owned_toolset = None


async def close_mcp_resources(
    capabilities: Sequence[AbstractCapability[AgentContext[object]]],
) -> None:
    """Finish owned MCP cleanup before propagating caller cancellation."""
    owned: dict[int, _MCPCapability] = {}

    def collect(capability: AbstractCapability[AgentContext[object]]) -> None:
        if isinstance(capability, _MCPCapability):
            owned[id(capability)] = capability

    for capability in capabilities:
        capability.apply(collect)

    async def close_owned() -> BaseException | None:
        failure: BaseException | None = None
        for capability in owned.values():
            try:
                await capability.close_resources()
            except BaseException as error:
                if failure is None:
                    failure = error
        return failure

    task = asyncio.create_task(close_owned())
    cancelled: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as error:
                cancelled = error
    failure = task.result()
    if cancelled is not None:
        if failure is not None:
            _raise_primary_after_cleanup(cancelled, failure)
        raise cancelled
    if failure is not None:
        _raise_cleanup_failure(failure)


def _raise_cleanup_failure(error: BaseException) -> NoReturn:
    if isinstance(error, (AIError, asyncio.CancelledError)):
        raise error
    raise AIError(
        ErrorCode.MCP_CLEANUP_FAILED,
        safe_details={"phase": "mcp_cleanup", "exception_type": type(error).__name__},
    ) from None


def _raise_primary_after_cleanup(
    primary_error: BaseException,
    cleanup_error: BaseException,
) -> NoReturn:
    if cleanup_error is primary_error:
        raise primary_error
    try:
        _raise_cleanup_failure(cleanup_error)
    except BaseException as typed_cleanup_error:
        raise primary_error from typed_cleanup_error


async def prepare_mcp_projections(
    servers: Sequence[MCPServerSpec],
    bindings: Mapping[str, _MCPBinding],
    *,
    asset_readers: Mapping[str, AssetStoreReader],
    sandboxed: bool,
    materializer: AssetMaterializer | None = None,
) -> dict[str, _MCPProjection]:
    """Verify selected Asset versions and expose existing local resource files."""
    projections: dict[str, _MCPProjection] = {}
    for server in servers:
        if server.transport != "stdio":
            continue
        binding = bindings.get(server.id)
        if binding is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_prepare", "reason": "frozen_server_binding_missing"},
            )
        if server.resource is None:
            if binding.versions is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "mcp_binding_prepare", "reason": "resource_versions_without_resource"},
                )
            projections[server.id] = _MCPProjection(
                server.id,
                tuple(server.args),
                (),
            )
            continue
        if binding.asset_source_id is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_prepare", "reason": "bound_asset_source_missing"},
            )
        reader = asset_readers.get(binding.asset_source_id)
        if reader is None:
            raise AIError(
                ErrorCode.CAPABILITY_REQUIRED_MISSING,
                safe_details={
                    "kind": "mcp_asset_source",
                    "asset_source_id": binding.asset_source_id,
                    "server_id": server.id,
                },
            )
        versions = _bound_resource_versions(server, binding)
        resource = await WorkspaceResource.from_asset_versions(
            server.id,
            reader,
            versions,
            materializer=materializer,
        )
        if resource is None and not versions and materializer is not None:
            materialized = await materializer.materialize(reader, versions)
            resource = WorkspaceResource(server.id, materialized.root)
        local_files = None if resource is None else resource.files
        arguments: list[str | WorkspaceResourcePath] = []
        for argument in server.args:
            if not argument.startswith("resource:"):
                arguments.append(argument)
                continue
            relative = argument[len("resource:") :]
            if local_files is None:
                raise AIError(
                    ErrorCode.CAPABILITY_REQUIRED_MISSING,
                    safe_details={"kind": "mcp_local_resource", "server_id": server.id},
                )
            arguments.append(
                WorkspaceResourcePath(server.id, relative)
                if sandboxed
                else str(local_files[relative])
            )
        projections[server.id] = _MCPProjection(
            server.id,
            tuple(arguments),
            (resource,) if sandboxed and resource is not None else (),
            None if resource is None or resource.source is None else str(resource.source),
        )
    return projections


async def materialize_mcp_capabilities(
    servers: Sequence[MCPServerSpec],
    selectors: Sequence[str],
    *,
    workspace_backend: "WorkspaceBackend | None",
    host_cwd: "str | None",
    bindings: Mapping[str, _MCPBinding],
    projections: Mapping[str, _MCPProjection],
    tool_operations: "ToolOperationBridge | None",
    tool_metrics: "ToolMetricContext | None",
    budget: "RunBudgetContext | None" = None,
    tool_effects: ToolEffects = "live",
    response_fixture: "_ToolResponseManifest | None" = None,
    result_callbacks: "RunCallbacks | None" = None,
    materializer: AssetMaterializer | None = None,
    input_limits: PromptLimits = PromptLimits(),
) -> tuple[AbstractCapability[AgentContext[object]], ...]:
    """Materialize compiler-selected MCP servers."""
    policy, required = _selector_policy(selectors)
    if response_fixture is not None:
        response_fixture.validate_servers(servers, selectors)
    values: list[AbstractCapability[AgentContext[object]]] = []
    try:
        for server in servers:
            if server.id not in policy:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
            binding = bindings.get(server.id)
            projection = projections.get(server.id)
            if binding is None or (
                response_fixture is None and server.transport == "stdio" and projection is None
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "mcp_materialization", "reason": "binding_or_stdio_projection_missing"},
                )
            if response_fixture is None:
                current_policy = _mcp_execution_policy(server, workspace_backend)
                if {key: value for key, value in binding.execution_policy.items()
                    if key != "tool_effect_policy"} != dict(current_policy):
                    raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT)
            allowed = policy[server.id]
            retained_policy = binding.execution_policy.get("tool_effect_policy", "non_replay_safe")
            fixed_policy = "non_replay_safe" if retained_policy == "non_replay_safe" else None

            toolset: MCPToolset | None = None
            mapped: AbstractToolset[object]
            if response_fixture is not None:
                recorded = response_fixture.server(server.id)
                for tool in recorded.tools:
                    if tool.tool_definition().name != _model_tool_name(server.id, tool.name):
                        raise AIError(ErrorCode.CAPABILITY_CONFLICT)
                mapped = _FixtureToolset(recorded, allowed)
            else:
                transport = _create_mcp_transport(
                    server,
                    workspace_backend=workspace_backend,
                    host_cwd=(
                        host_cwd if projection is None or projection.resource_root is None
                        else projection.resource_root
                    ),
                    args=() if projection is None else projection.args,
                    resources=() if projection is None else projection.resources,
                    cwd_resource_id=(
                        server.id
                        if projection is not None and projection.resource_root is not None
                        else None
                    ),
                )
                toolset = MCPToolset(transport, server=server)
                mapped = _MCPModelToolset(
                    toolset,
                    server.id,
                    allowed,
                    required.get(server.id, frozenset()),
                    effect_policy=fixed_policy,
                    input_callbacks=result_callbacks, materializer=materializer, input_limits=input_limits,
                    local_input_paths=server.transport == "stdio" and current_policy.get("boundary") == "host-stdio",
                )
            boundary = BoundaryToolset(
                (mapped,),
                {},
                id=f"linktools.mcp.{server.id}",
                descriptor=_mcp_descriptor(
                    CapabilityRef("mcp", server.id, server.revision),
                    fixed_policy,
                ),
                result_callbacks=result_callbacks if response_fixture is None else None,
                prepare_arguments=mapped.prepare_arguments if response_fixture is None else None,
                tool_operations=tool_operations,
                tool_metrics=tool_metrics,
                budget=budget,
                tool_effects=tool_effects,
            )
            values.append(
                _MCPCapability(
                    f"linktools.ai.mcp.{server.id}",
                    boundary,
                    toolset,
                )
            )
            _logger.debug(
                "MCP server materialized: server=%s transport=%s selected_tools=%s",
                server.id,
                server.transport,
                "*" if allowed is None else tuple(sorted(allowed)),
            )
    except BaseException as primary_error:
        try:
            await close_mcp_resources(values)
        except BaseException as cleanup_error:
            _raise_primary_after_cleanup(primary_error, cleanup_error)
        raise
    return tuple(values)



def _mcp_descriptor(
    contract: CapabilityRef, fixed_policy: ToolEffectPolicy | None,
) -> Callable[[Mapping[str, object] | None], ManagedToolDescriptor]:
    def descriptor(metadata: Mapping[str, object] | None) -> ManagedToolDescriptor:
        return replace(
            managed_tool_descriptor_from_metadata(_mcp_tool_metadata(metadata, effect_policy=fixed_policy)),
            capability_ref=contract,
        )
    return descriptor


def _bound_resource_versions(
    server: MCPServerSpec,
    binding: _MCPBinding,
) -> "dict[str, AssetVersionRef]":
    if binding.versions is None:
        raise AIError(
            ErrorCode.CAPABILITY_REQUIRED_MISSING,
            safe_details={"kind": "mcp_resource", "server_id": server.id},
        )
    if server.resource is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_resource_versions", "reason": "server_resource_missing"},
        )
    prefix = f"{server.resource.id}/"
    values: dict[str, AssetVersionRef] = {}
    for version in binding.versions:
        if (
            version.key.kind != server.resource.kind
            or not version.key.id.startswith(prefix)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_resource_versions", "reason": "asset_kind_or_key_prefix_mismatch"},
            )
        relative = version.key.id[len(prefix) :]
        validate_resource_path(relative)
        if relative in values:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_resource_versions", "reason": "duplicate_relative_asset_path"},
            )
        values[relative] = version
    validate_resource_tree(values)
    for argument in server.args:
        if argument.startswith("resource:"):
            relative = argument[len("resource:") :]
            if relative not in values:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    return {relative: values[relative] for relative in sorted(values)}


def _selector_policy(
    selectors: Sequence[str],
) -> "tuple[dict[str, frozenset[str] | None], dict[str, frozenset[str]]]":
    result: dict[str, set[str] | None] = {}
    required: dict[str, set[str]] = {}
    for selector in selectors:
        parsed = parse_mcp_tool_selector(selector)
        if parsed is None:
            continue
        server_id, tool = parsed
        if tool is None:
            result[server_id] = None
            continue
        required.setdefault(server_id, set()).add(tool)
        current = result.get(server_id)
        if current is None and server_id in result:
            continue
        if current is None:
            current = set()
            result[server_id] = current
        current.add(tool)
    return (
        {
            server_id: None if tools is None else frozenset(tools)
            for server_id, tools in result.items()
        },
        {
            server_id: frozenset(tools)
            for server_id, tools in required.items()
        },
    )


def _model_tool_name(server_id: str, tool_name: str) -> str:
    mcp_tool_selector(server_id, tool_name)
    server_token = mcp_server_name_token(server_id)
    tool_token = canonical_sha256(
        {
            "version": 1,
            "kind": "mcp-tool-name",
            "server_id": server_id,
            "tool_name": tool_name,
        }
    )[:24]
    return f"mcp__{server_token}__{tool_token}"


def _mcp_execution_policy(
    server: MCPServerSpec,
    workspace_backend: "WorkspaceBackend | None",
) -> Mapping[str, JsonValue]:
    if server.transport != "stdio":
        return {"version": 1, "boundary": "host-network"}
    if not isinstance(workspace_backend, SupportsStdio):
        raise AIError(ErrorCode.SANDBOX_UNAVAILABLE)
    policy = dict(workspace_backend.stdio_execution_policy())
    if server.resource is not None:
        policy["cwd"] = "resource"
    return policy


__all__ = []
