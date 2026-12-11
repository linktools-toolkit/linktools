#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime feature registrations and current source resolution."""

import functools
import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import replace, dataclass, field
from types import MappingProxyType
from typing import Generic, Literal, TypeVar, get_type_hints

from linktools.core import environ
from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, WrapperCapability
from pydantic_ai.tools import RunContext as PydanticRunContext
from pydantic_ai.workspaces import WorkspaceBackend

from ..agent import AgentRecording, AgentRecordRule, bind_recording
from ..asset import AssetStoreReader
from ..core import CommitPolicy, ImmutableJsonMapping, JsonValue, PromptLimits
from ..core.defaults import DEFAULTS
from ..errors import AIError, ErrorCode
from ..model import ModelBinding
from ..spec import (
    AgentRecordRef,
    AgentSpec,
    AgentUsageLimits,
    CapabilityRef,
    MCPServerSpec,
    RepositoryInstructionDocument,
    RepositoryInstructions,
    ThinkingValue,
    parse_mcp_tool_selector,
)
from ..storage import StorageRevision
from ..workspace import LocalWorkspaceBackend, Workspace
from ..capability import (
    AgentResultCapability,
    ToolCallIdentity,
    AgentContext,
    AssetCapability,
    CapabilityContribution,
    CapabilityLoadContext,
    ToolEffectPolicy,
    TraceCapability,
    is_tool_effect_policy,
    tool_metadata,
)


AppT = TypeVar("AppT")
_logger = environ.get_logger("ai.runtime.features")


_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True, slots=True)
class RuntimeFeaturesResolution(Generic[AppT]):
    """Declarations and read-only Asset versions from one resolution."""

    group_id: str
    contributions: tuple[CapabilityContribution[AppT], ...]
    source_revision: "StorageRevision | None"
    workspace: "Workspace | None"
    instructions: RepositoryInstructions
    _asset_reader: "AssetStoreReader | None" = field(repr=False, compare=False)
    models: Mapping[str, ModelBinding | Callable[[], ModelBinding]] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False,
    )
    workspace_factory: "Callable[..., WorkspaceBackend] | None" = field(default=LocalWorkspaceBackend, repr=False, compare=False)
    limits: PromptLimits = field(default_factory=PromptLimits)
    defaults: Mapping[str, JsonValue] = field(default_factory=dict)
    filter: Callable[[AgentSpec, CapabilityContribution[object]], bool] | None = field(
        default=None, repr=False, compare=False,
    )
    execution_commit: CommitPolicy = field(default_factory=CommitPolicy.sync)
    record_rules: Mapping[tuple[str, int], AgentRecordRule] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise ValueError("resolution group_id must be non-empty")
        if not isinstance(self.limits, PromptLimits):
            raise TypeError("limits must be PromptLimits")
        _validate_filter(self.filter)
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "record_rules", MappingProxyType(dict(self.record_rules)))
        object.__setattr__(self, "defaults", _freeze_defaults(self.defaults))
        contributions = tuple(self.contributions)
        if any(
            not isinstance(value, CapabilityContribution)
            for value in contributions
        ):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        if not isinstance(self.instructions, RepositoryInstructions):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        if (self._asset_reader is None) != (self.source_revision is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_feature_source", "reason": "asset_reader_revision_presence_mismatch"},
            )
        if (
            self.source_revision is not None
            and not isinstance(self.source_revision, StorageRevision)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_feature_source", "reason": "invalid_source_revision_type"},
            )
        trace_defaults = self.defaults.get("trace")
        if trace_defaults:
            assert isinstance(trace_defaults, dict)  # _freeze_defaults validates the namespaces.
            builtin = DEFAULTS["trace"]
            timing = CommitPolicy.batch().resolve_batch(
                batch_size=trace_defaults.get("batch_size", builtin["batch_size"]),
                flush_interval=trace_defaults.get("flush_interval", builtin["flush_interval"]),
            )

            def resolve_trace(capability: AbstractCapability[AgentContext[AppT]]) -> AbstractCapability[AgentContext[AppT]]:
                if isinstance(capability, TraceCapability):
                    return capability.with_commit_defaults(
                        batch_size=timing.batch_size, flush_interval=timing.flush_interval,
                    )
                if isinstance(capability, WrapperCapability):
                    wrapped = capability.wrapped.visit_and_replace(resolve_trace)
                    if wrapped is not capability.wrapped:
                        rebound = copy(capability)
                        rebound.wrapped = wrapped
                        return rebound
                return capability

            resolved = []
            for item in contributions:
                if item.scope == "runtime" and isinstance(item.value, AbstractCapability):
                    capability = item.value.visit_and_replace(resolve_trace)
                    if capability is not item.value:
                        item = replace(item, value=capability)
                resolved.append(item)
            contributions = tuple(resolved)
        object.__setattr__(self, "contributions", contributions)

    @property
    def asset_reader(self) -> "AssetStoreReader | None":
        """Return read-only access to this resolution's source resources."""
        return self._asset_reader



@dataclass(frozen=True, slots=True)
class RuntimeFeaturesSource(Generic[AppT]):
    """Borrow a live declaration source whose resources the caller manages."""

    declaration: "RuntimeFeatures[AppT]"

    def __post_init__(self) -> None:
        if not isinstance(self.declaration, RuntimeFeatures):
            raise TypeError("declaration must be RuntimeFeatures")

    async def resolve(self) -> "RuntimeFeaturesResolution[AppT]":
        return await self.declaration.resolve()

    def agent_result_capabilities(
        self, refs: Sequence[CapabilityRef],
    ) -> tuple[AgentResultCapability[AppT], ...] | None:
        """Find selected custom result hooks without resolving any asset sources."""
        registered = {
            (item.kind, item.id): item for item in self.declaration._contributions
            if item.kind == "capability" and item.scope == "agent"
        }
        projectors: list[AgentResultCapability[AppT]] = []
        for ref in refs:
            item = registered.get((ref.kind, ref.id))
            if item is not None and isinstance(item.value, AbstractCapability):
                hooks = AgentResultCapability.collect(item.value)
                if hooks and item.revision != ref.revision:
                    return None
                projectors.extend(hooks)
        return tuple(projectors)


class RuntimeFeatures(Generic[AppT]):
    """Register and resolve one named set of runtime candidate definitions."""

    def __init__(
        self,
        group_id: str = "default",
        *,
        workspace_factory: "Callable[..., WorkspaceBackend] | None" = LocalWorkspaceBackend,
        limits: PromptLimits | None = None,
        defaults: Mapping[str, JsonValue] | None = None,
        execution_commit: CommitPolicy = CommitPolicy.sync(),
        filter: Callable[[AgentSpec, CapabilityContribution[object]], bool] | None = None,
    ) -> None:
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("capability group id must be a non-empty string")
        if not isinstance(execution_commit, CommitPolicy) or execution_commit.mode not in {"sync", "terminal"}:
            raise ValueError("Execution requires sync or terminal commit")
        self._execution_commit = execution_commit
        self._defaults = _freeze_defaults({} if defaults is None else defaults)
        _validate_filter(filter)
        self._limits = PromptLimits() if limits is None else limits
        if not isinstance(self._limits, PromptLimits):
            raise TypeError("limits must be PromptLimits")
        self._filter = filter
        self._id = group_id
        self._workspace_factory = workspace_factory
        self._contributions: list[CapabilityContribution[AppT]] = []
        self._models: dict[str, ModelBinding | Callable[[], ModelBinding]] = {}
        self._record_rules: dict[tuple[str, int], AgentRecordRule] = {}

    @property
    def id(self) -> str:
        return self._id

    @property
    def defaults(self) -> Mapping[str, JsonValue]:
        """Return frozen, namespaced settings for declaration-time consumers."""
        return self._defaults

    def with_defaults(self, defaults: Mapping[str, JsonValue]) -> "RuntimeFeatures[AppT]":
        """Copy the declarations with a new defaults map, borrowing the same resources."""
        features = copy(self)
        features._defaults = _freeze_defaults(defaults)
        features._contributions = list(self._contributions)
        features._models = dict(self._models)
        features._record_rules = dict(self._record_rules)
        return features

    @property
    def filter(self) -> Callable[[AgentSpec, CapabilityContribution[object]], bool] | None:
        return self._filter

    @filter.setter
    def filter(self, value: Callable[[AgentSpec, CapabilityContribution[object]], bool] | None) -> None:
        _validate_filter(value)
        self._filter = value

    @property
    def assets(self) -> "AssetCapability[AppT] | None":
        """Return the declared Asset source for Runtime composition."""
        return _runtime_declarations(self._contributions)[0]

    @property
    def workspace(self) -> "Workspace | None":
        filesystem = _runtime_declarations(self._contributions)[1]
        return None if filesystem is None else filesystem.workspace

    @property
    def workspace_factory(self) -> "Callable[..., WorkspaceBackend] | None":
        return self._workspace_factory

    def _register(self, contribution: CapabilityContribution[AppT]) -> None:
        identity = (contribution.kind, contribution.id)
        for index, current in enumerate(self._contributions):
            if (current.kind, current.id) == identity:
                self._contributions[index] = contribution
                return
        self._contributions.append(contribution)

    def model(self, name: str, binding: ModelBinding | Callable[[], ModelBinding]) -> None:
        """Declare a route; synchronous loaders resolve one binding for each agent run."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("model route must be non-empty")
        if inspect.iscoroutinefunction(binding):
            raise TypeError("model loaders must be synchronous")
        self._models[name] = binding

    def tool(
        self,
        function: Callable[..., object],
        *,
        name: "str | None" = None,
        revision: int = 1,
        effect_policy: ToolEffectPolicy = "replay_safe",
        plan_safe: bool = False,
        sequential: bool = False,
    ) -> "Tool[AgentContext[AppT]]":
        """Register one ordinary model-visible Python tool."""
        _validate_tool_effect_policy(effect_policy, plan_safe)
        tool_name = name or function.__name__
        _validate_business_tool_name(tool_name)
        adapted = _adapt_tool(function, name=tool_name, sequential=sequential)
        adapted.metadata = tool_metadata(
            effect_policy=effect_policy,
            plan_safe=plan_safe,
            tool_class="business",
            base=adapted.metadata,
        )
        self._register(
            CapabilityContribution.from_opaque(
                "tool",
                tool_name,
                adapted,
                revision=revision,
            )
        )
        return adapted

    def capability(
        self,
        capability: "AbstractCapability[AgentContext[AppT]]",
        *,
        id: "str | None" = None,
        revision: int = 1,
        config: "Mapping[str, JsonValue] | None" = None,
        scope: Literal["agent", "runtime"] = "runtime",
        tools: Sequence[CapabilityRef] | None = None,
    ) -> "AbstractCapability[AgentContext[AppT]]":
        """Register Runtime-wide behavior, or explicitly opt into Agent selection.

        Runtime-scoped capabilities bypass Agent selection and are current host
        policy, outside durable Agent bindings. They must not defer loading.
        For agent-scoped SDK Capability declarations on checkpointed Sessions,
        tools lists registered tool revisions. Change the capability revision
        when membership changes. Agent capabilities can provide model-facing
        tool notes through their own `get_tool_usage()` method.
        """
        if not isinstance(capability, AbstractCapability):
            raise TypeError("capability must be an AbstractCapability")
        capability_id = _capability_registration_id(capability, id)
        contribution = CapabilityContribution.from_opaque(
            "capability", capability_id, capability, revision=revision,
            config=config, scope=scope, tool_members=None if tools is None else tuple(tools),
        )
        previous = [item for item in self._contributions
                    if (item.kind, item.id) != (contribution.kind, contribution.id)]
        _runtime_declarations((*previous, contribution))
        self._register(contribution)
        return capability

    def agent(
        self,
        name: str,
        *,
        revision: int = 1,
        model: str = "default",
        system_prompt: str = "",
        instructions: "str | Sequence[str]" = (),
        allow_tools: Sequence[str] = ("*",),
        allow_skills: Sequence[str] = ("*",),
        preload_skills: Sequence[str] = (),
        allow_subagents: Sequence[str] = ("*",),
        allow_capabilities: Sequence[str] = ("*",),
        usage_limits: "AgentUsageLimits | None" = None,
        planning: bool = False,
        thinking: ThinkingValue = None,
        tool_retries: int | None = None,
        output_retries: int | None = None,
        input_schema: "Mapping[str, JsonValue] | None" = None,
        output_schema: "Mapping[str, JsonValue] | None" = None,
        record: Mapping[str, AgentRecordRef] | None = None,
        description: "str | None" = None,
        metadata: "Mapping[str, JsonValue] | None" = None,
    ) -> AgentSpec:
        """Register one declarative Agent for subsequent resolutions."""
        CapabilityContribution.validate_revision(revision)
        values = (instructions,) if isinstance(instructions, str) else tuple(instructions)
        spec = AgentSpec(
            id=name,
            model=model,
            system_prompt=system_prompt,
            instructions=values,
            allow_tools=tuple(allow_tools),
            allow_skills=tuple(allow_skills),
            preload_skills=tuple(preload_skills),
            allow_subagents=tuple(allow_subagents),
            allow_capabilities=tuple(allow_capabilities),
            usage_limits=usage_limits,
            planning=planning,
            thinking=thinking,
            tool_retries=tool_retries,
            output_retries=output_retries,
            input_schema=input_schema,
            output_schema=output_schema,
            record={} if record is None else record,
            description=description,
            metadata={} if metadata is None else metadata,
            revision=revision,
        )
        self._register(CapabilityContribution.from_declaration(spec))
        return spec

    def record(self, rule: AgentRecordRule) -> AgentRecordRule:
        """Register one revisioned recording rule for subsequent Agent resolutions."""
        key = (rule.id, rule.revision)
        if key in self._record_rules:
            raise AIError(ErrorCode.CAPABILITY_CONFLICT, "record rule revision is already registered")
        self._record_rules[key] = rule
        return rule

    def bind_recording(self, references: Mapping[str, AgentRecordRef]) -> AgentRecording | None:
        """Resolve the named rules pinned by an admitted Agent."""
        return bind_recording(references, self._record_rules)

    def mcp(self, server: MCPServerSpec) -> MCPServerSpec:
        """Register an MCP declaration, binding resources in each resolution."""
        if not isinstance(server, MCPServerSpec):
            raise TypeError("server must be MCPServerSpec")
        self._register(CapabilityContribution.from_declaration(server))
        return server

    async def resolve(self) -> "RuntimeFeaturesResolution[AppT]":
        """Resolve current registrations, routes and loaders for one caller."""
        from ..capability import capture_contributions

        registered = tuple(self._contributions)
        assets, _, _, _ = _runtime_declarations(registered)
        limits = self._limits
        models = MappingProxyType(dict(self._models))
        capability_filter = self._filter
        record_rules = MappingProxyType(dict(self._record_rules))
        contributions = list(registered)
        instruction_documents: list[RepositoryInstructionDocument] = []
        context: CapabilityLoadContext | None = None
        source_revision: StorageRevision | None = None
        asset_reader: AssetStoreReader | None = None
        if assets is not None:
            context, loaded = await assets.load(self._id)
            for value in loaded:
                if isinstance(value, RepositoryInstructionDocument):
                    instruction_documents.append(value)
                else:
                    if value.kind == "capability" and isinstance(value.value, AbstractCapability):
                        if AgentResultCapability.collect(value.value):
                            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                                          "AgentResultCapability requires direct host registration")
                    contributions.append(value)
            source_revision = context.source_revision
            asset_reader = context.asset_reader
        runtime_tools, _, workspace = _project_capabilities(contributions)
        captured_items = capture_contributions((*contributions, *runtime_tools), context=context)
        capture = RuntimeFeaturesResolution(
            self._id,
            captured_items,
            source_revision,
            workspace,
            RepositoryInstructions(tuple(instruction_documents)),
            asset_reader,
            models=models,
            workspace_factory=self._workspace_factory,
            limits=limits,
            defaults=self._defaults,
            execution_commit=self._execution_commit,
            filter=capability_filter,
            record_rules=record_rules,
        )
        _logger.info(
            "capability group resolved: group=%s contributions=%d instructions=%d "
            "source_revision=%s",
            self._id,
            len(captured_items),
            len(instruction_documents),
            None if source_revision is None else source_revision.value,
        )
        return capture

    def borrow(self) -> "RuntimeFeaturesSource[AppT]":
        """Expose live declarations without transferring their resource ownership."""
        return RuntimeFeaturesSource(self)


def _runtime_declarations(contributions):
    """Find host resources without materializing their tool schemas."""
    registered = tuple(item for item in contributions if item.kind == "capability")
    if not registered:
        return None, None, (), ()

    from ..capability import (
        FileSystemCapability,
        MemoryCapability,
        ProviderMessagesCapability,
        ReferencedInputsCapability,
        ShellCapability,
        ToolResponsesCapability,
    )

    filesystem_capabilities: list[FileSystemCapability] = []
    shells: list[ShellCapability] = []
    memories: list[MemoryCapability] = []
    asset_capabilities: list[AssetCapability] = []
    response_capabilities: list[ToolResponsesCapability] = []
    def collect(value: AbstractCapability[object]) -> None:
        if isinstance(value, WrapperCapability):
            collect(value.wrapped)
        elif isinstance(value, CombinedCapability):
            for child in value.capabilities:
                collect(child)
        elif isinstance(value, ToolResponsesCapability):
            response_capabilities.append(value)
        elif isinstance(value, AssetCapability):
            asset_capabilities.append(value)
        elif isinstance(value, ShellCapability):
            shells.append(value)
        elif isinstance(value, MemoryCapability):
            memories.append(value)
        elif isinstance(value, FileSystemCapability):
            filesystem_capabilities.append(value)
        else:
            def collect_leaf(leaf: AbstractCapability[object]) -> None:
                if isinstance(leaf, (ReferencedInputsCapability, ProviderMessagesCapability)) and scope != "agent":
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                                  f"{type(leaf).__name__} requires Agent scope")
                if isinstance(leaf, ToolResponsesCapability):
                    response_capabilities.append(leaf)
                elif isinstance(leaf, ShellCapability):
                    shells.append(leaf)
                elif isinstance(leaf, MemoryCapability):
                    memories.append(leaf)
                elif isinstance(leaf, FileSystemCapability):
                    filesystem_capabilities.append(leaf)
                elif isinstance(leaf, AssetCapability):
                    asset_capabilities.append(leaf)

            value.apply(collect_leaf)
    for contribution in registered:
        scope = contribution.scope
        before = tuple(map(len, (filesystem_capabilities, shells, memories, asset_capabilities, response_capabilities)))
        collect(contribution.value)
        after = tuple(map(len, (filesystem_capabilities, shells, memories, asset_capabilities, response_capabilities)))
        if scope != "runtime" and before != after:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                          "host capabilities require Runtime scope")
    if any(len(values) > 1 for values in (filesystem_capabilities, asset_capabilities, response_capabilities)):
        raise AIError(ErrorCode.CAPABILITY_CONFLICT)
    return (asset_capabilities[0] if asset_capabilities else None,
            filesystem_capabilities[0] if filesystem_capabilities else None,
            tuple(shells), tuple(memories))


def _project_capabilities(contributions):
    """Materialize current host tools once for this resolution."""
    assets, filesystem, shells, memories = _runtime_declarations(contributions)
    tools = []
    for capability in (*memories, *shells):
        tools.extend(CapabilityContribution.from_opaque("tool", tool.name, tool)
                     for tool in capability.tool_definitions())
    workspace = None
    if filesystem is not None:
        from ..capability import filesystem_tool_declarations

        workspace = filesystem.workspace
        declarations = {item.name: item for item in filesystem_tool_declarations()}
        tools.extend(CapabilityContribution.from_opaque("tool", tool.name, tool,
                     revision=declarations[tool.name].revision) for tool in filesystem.tool_definitions())
    return tuple(tools), assets, workspace


def _validate_filter(value: object) -> None:
    if value is not None and not callable(value):
        raise TypeError("filter must be callable or None")


def _freeze_defaults(value: Mapping[str, JsonValue]) -> ImmutableJsonMapping:
    frozen = ImmutableJsonMapping(value)
    if any(not isinstance(section, dict) for section in frozen.values()):
        raise TypeError("defaults namespaces must contain JSON objects")
    return frozen


def _tool_context(ctx: PydanticRunContext[AgentContext[object]]) -> AgentContext[object]:
    if ctx.run_id is None or ctx.tool_call_id is None or ctx.tool_name is None:
        return ctx.deps

    return ctx.deps.with_tool_call(ToolCallIdentity.from_context(ctx), ctx.messages)


def _adapt_tool(function: Callable[..., object], *, name: str, sequential: bool) -> Tool:
    if not callable(function):
        raise TypeError("tool function must be callable")
    signature = inspect.signature(function)
    parameters = tuple(signature.parameters.values())
    if not parameters:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, "tool requires AgentContext")

    invoke: Callable[..., object]
    if inspect.iscoroutinefunction(function):
        async def invoke_async(
            runtime_context: PydanticRunContext[AgentContext[object]],
            /,
            *args: object,
            **kwargs: object,
        ) -> object:
            return await function(
                _tool_context(runtime_context),
                *args,
                **kwargs,
            )

        invoke = functools.wraps(function)(invoke_async)
    else:
        def invoke_sync(
            runtime_context: PydanticRunContext[AgentContext[object]],
            /,
            *args: object,
            **kwargs: object,
        ) -> object:
            return function(_tool_context(runtime_context), *args, **kwargs)

        invoke = functools.wraps(function)(invoke_sync)

    first = parameters[0].replace(
        annotation=PydanticRunContext[AgentContext[object]],
    )
    invoke.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=(first, *parameters[1:]),
    )
    invoke.__annotations__ = {
        **get_type_hints(function, include_extras=True),
        parameters[0].name: first.annotation,
    }
    return Tool(invoke, takes_ctx=True, name=name, sequential=sequential)


def _validate_business_tool_name(value: str) -> None:
    if (
        not isinstance(value, str)
        or _TOOL_NAME.fullmatch(value) is None
        or value.startswith(("linktools.", "mcp__"))
    ):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    if parse_mcp_tool_selector(value) is not None:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)


def _capability_registration_id(
    value: AbstractCapability[object],
    explicit_id: str | None = None,
) -> str:
    capability_id = value.id
    if capability_id is None:
        if value.defer_loading or explicit_id is None:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        capability_id = explicit_id
    elif explicit_id is not None and explicit_id != capability_id:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    if not isinstance(capability_id, str) or not capability_id.strip():
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    return capability_id



def _validate_tool_effect_policy(effect_policy: str, plan_safe: bool) -> None:
    if not is_tool_effect_policy(effect_policy):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    if not isinstance(plan_safe, bool):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)



__all__ = ["RuntimeFeatures", "RuntimeFeaturesSource", "RuntimeFeaturesResolution"]
