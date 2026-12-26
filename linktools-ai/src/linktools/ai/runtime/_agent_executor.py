#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned Pydantic AI execution driver."""

from __future__ import annotations

import asyncio
import uuid
from copy import copy
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Collection,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Protocol

from linktools.core import environ
from pydantic import ValidationError
from pydantic_ai.workspaces import WorkspaceBackend
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai import TextOutput, ToolOutput
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    WrapperCapability,
    PrepareTools,
    ProcessEventStream,
    Thinking,
)
from pydantic_ai.exceptions import (
    ConcurrencyLimitExceeded,
    ContentFilterError,
    OutputTokenLimitExceeded,
    RunCancelled,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolReturnPart,
    ToolCallPart,
)
from pydantic_ai.models import Model, ModelResponse
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    ToolDefinition,
)
from pydantic_ai.tools import (
    RunContext as PydanticRunContext,
)
from pydantic_ai.toolsets import (
    AbstractToolset,
    DynamicToolset,
    FunctionToolset,
    ToolsetTool,
    WrapperToolset,
)
from pydantic_ai.usage import RunUsage, UsageLimitExceeded, UsageLimits

from ..agent import AgentBinding, CompiledAgent, AssistantTextOutput, output_validation_error
from ..asset import AssetMaterializer, AssetStoreReader, AssetVersionRef
from ..capability import (
    AgentCallCapability,
    AgentContext,
    COMMAND_JOBS,
    FILE_TOOLS,
    MEMORY_STORE,
    TRACE_RUNS,
    CapabilityContribution,
    RunCallbacks,
    RunCallbackScope,
    bind_run_callbacks,
    PydanticToolControlCapability,
    ProviderMessagesCapability,
    ReferencedInputsCapability,
    SkillCapability,
    SkillDefinition,
    SkillInput,
    SkillSourceRegistry,
    SubagentCapability,
    SubagentDelegate,
    ToolPrompt,
    ToolResultsCapability,
    ToolPromptCapability,
    tool_class_from_metadata,
    tool_compaction_keep_result_from_metadata,
    tool_context_dedupe_from_metadata,
    tool_plan_safe_from_metadata,
    validate_tool_metadata,
    FileSystemCapability,
    MemoryCapability,
    ShellCapability,
    tool_effect_policy_from_metadata,
)
from ..core import (
    ExecutionDeltaType,
    ExecutionEventType,
    ExecutionMode,
    JsonValue,
    PromptLimits,
    ThinkingValue,
    ToolEffects,
    ToolOperationStatus,
    UsageMetrics,
    canonical_sha256,
    normalize_json_value,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..model import FallbackBinding, ModelBinding, UserPromptInput, model_binding_error, validate_model_inputs
from ..observe import MetricMeasurement, MetricRecorder, Observation
from ..observe.service import MetricsService, record_metric_observation
from ..spec import mcp_model_tool_identity
from ..spec import CapabilityRef, RepositoryInstructions, SkillSpec, SubagentRef
from ..workspace import (
    WorkspaceResource,
    SupportsClose,
    SupportsCommandJobs,
    SupportsResources,
    Workspace,
)

from ._budget import RunBudgetContext, RunBudgetCapability
from ._current_toolsets import create_business_toolset, create_current_toolset
from ._tool_metrics import ToolMetricContext
from ._capabilities import compose_platform_capabilities, runtime_feature_leaves
from ._feature_policy import _RuntimeFeaturePolicy, _runtime_feature_policy
from ._agent_run_recorder import AgentRunRecorder
from ..persistence import PersistenceDomain
from ..persistence.runs import InMemoryStepArchive, RuntimeAgentRunStore, StagingAgentRunStore
from ..execution import PendingDeferredCall
from ._compaction import CompactionPolicy
from ..inputs import CanonicalUserInput
from ..observe.journal import ModelRequestJournal
from pydantic_ai_harness.memory import MemoryStore
from ._metric_capability import ModelObservationCapability
from ._output_limit import MODEL_OUTPUT_LIMIT_REASON, ModelOutputRetryPolicy, OutputLimitCorrection
from ..capability.planning import PlanningStore
from ._harness import (
    BindReferencedInputOrigins, ReinjectRuntimeSystemPrompt, SummaryProviderModel,
    FallbackProviderModel,
)
from ..capability.steps import AtomicStepPersistence, StepBoundaryCapabilities
from ..model.messages import session_compaction_summaries, without_history_system_prompts
from ._repository_instructions import _RepositoryInstructionCapability
from ._tool import RuntimeToolOperationBridge, ToolOperationBridge
from ..capability import ToolResponseFixture
from ._tool_response_fixture import _ToolResponseManifest, _load_tool_response_fixture
from ._tool_boundary import (
    ManagedToolDescriptor,
    RepositoryInstructionBoundary,
    BoundaryToolset,
    _ClaimedLeaf,
    managed_tool_descriptor_from_metadata,
    tool_capability_ref,
)
from ._output_preview import OutputPreview
from ._tool_metrics import (
    ToolMetricsCapability,
)
from ..model.messages import CANONICAL_OUTPUT_TOOL_NAME, delegate_result_summary, rehydrate_deferred_tool_results, tool_delivery_summary, tool_error_message, tool_return_content_digest
from ..persistence.contracts import LoadedContextMessage, LoadedModelContext
from ..persistence.runs import AgentRunCheckpoint, AgentRunStore

_logger = environ.get_logger("ai.runtime.agent_executor")
_SECONDARY_ERROR_CODE_KEY = "secondary_error_code"
_ORDINARY_WORKSPACE_TOOLS = frozenset({"list_files", "read_file"})
_ORDINARY_TOOL_TURN_LIMIT = 8
_PLAN_SAFE_FRAMEWORK_TOOL_KINDS = frozenset({"capability-load", "tool-search"})


@dataclass(frozen=True, slots=True)
class LiveDelta:
    event_type: ExecutionDeltaType
    content: str
    position: Mapping[str, JsonValue] | None = None


@dataclass(frozen=True, slots=True)
class DurableBoundary:
    event_type: ExecutionEventType
    payload: JsonValue
    live_error_message: str | None = None


AgentEmission = LiveDelta | DurableBoundary
EventSink = Callable[[AgentEmission], Awaitable[None]]


class UsageSink(Protocol):
    def __call__(self, usage: UsageMetrics) -> None: ...


@dataclass(frozen=True, slots=True)
class AgentExecutionResult:
    agent_run_id: str
    output: JsonValue
    messages: list[ModelMessage]
    usage: UsageMetrics
    compacted_context: tuple[ModelMessage, ...] | None = None


AgentExecutionOutcome = AgentExecutionResult | DeferredToolRequests


_NativeSubagentLeaf = Callable[[SubagentCapability], _ClaimedLeaf]


async def _require_claimed_subagent(*_args, **_kwargs):
    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)


@dataclass(frozen=True, slots=True)
class _RegenerableAttemptState:
    """One attempt's generation and retained continuation facts."""

    generation: int = 1
    continuation: Sequence[ModelMessage] | None = None
    deferred_tool_results: DeferredToolResults | None = None
    deferred_approvals: tuple[PendingDeferredCall, ...] = ()
    output_retries_used: int = 0
    settled_native_subagents: bool = False
    previous_turn_interrupted: bool = False


@dataclass(frozen=True, slots=True)
class _AgentRunScope:
    binding: AgentBinding
    context: AgentContext[object]
    workspace: "Workspace | None"
    limits: PromptLimits
    execution_cwd: "str | None"
    user_prompt: CanonicalUserInput | None
    history: list[ModelMessage]
    initial_context: LoadedModelContext
    agent_conversation_id: str
    run_store: AgentRunStore
    agent_run_id: str
    agent_run_seq: int
    history_producer_generation: int | None = None
    output_retries_used: int = 0
    resume_pending_response: bool = False
    initial_attachments: tuple[Mapping[str, JsonValue], ...] = ()
    history_id: str | None = None
    memory_tool_names: tuple[str, ...] = ()
    stage_session_trace: bool = False
    plan_store_resolver: (
        Callable[[PydanticRunContext[object]], PlanningStore] | None
    ) = None
    workspace_backend: "WorkspaceBackend | None" = None
    workspace_provider: Callable[[], Awaitable[WorkspaceBackend | None]] | None = None
    register_tool_cleanup: Callable[[Callable[[bool], Awaitable[None]]], None] | None = None
    skill_resource_paths: Mapping[str, "str | None"] = field(default_factory=dict)
    initial_skills: tuple[SkillDefinition, ...] | None = None
    preload_skills: tuple[SkillDefinition, ...] = ()
    preload_skill_inputs: tuple[Mapping[str, JsonValue], ...] | None = None
    mode: ExecutionMode = "run"
    planning: bool = False
    regenerable: bool = False
    session_feature_policy: _RuntimeFeaturePolicy | None = None
    previous_turn_interrupted: bool = False
    before_first_model_dispatch: Callable[[], Awaitable[None]] | None = None
    canonical_step: AtomicStepPersistence | None = None
    split_step: bool = False
    thinking: ThinkingValue = None
    parent_agent_run_id: str | None = None
    subagent_available: bool = False
    subagent_descriptions: Mapping[str, str | None] = field(default_factory=dict)
    subagent_delegate: SubagentDelegate | None = None
    native_subagent_leaf: _NativeSubagentLeaf | None = None
    event_sink: EventSink | None = None
    streamed_output_bytes: int | None = None
    usage_sink: UsageSink | None = None
    completed_metric_sink: Callable[[Observation], None] | None = None
    tool_operations: ToolOperationBridge | None = None
    tool_response_ref: AssetVersionRef | None = None
    tool_effects: ToolEffects = "live"
    response_fixture: _ToolResponseManifest | None = None
    budget: RunBudgetContext | None = None
    replace_history_system_prompt: bool = False
    context_target_tokens: int | None = None
    repository_instructions: RepositoryInstructions | None = None
    repository_instruction_boundary: RepositoryInstructionBoundary | None = None
    deferred_tool_results: DeferredToolResults | None = None
    deferred_approvals: tuple[PendingDeferredCall, ...] = ()
    deferred_capability_refs: dict[str, CapabilityRef] = field(default_factory=dict)
    capture_compacted_context: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"run", "plan"} or not isinstance(self.planning, bool):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if self.mode == "plan" and not self.planning:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not isinstance(self.subagent_available, bool) or not isinstance(
            self.replace_history_system_prompt, bool
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if self.event_sink is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)


class AgentExecutor:
    """Execute one exact Agent binding inside a Runtime-owned execution scope."""

    def __init__(
        self,
        skill_sources: SkillSourceRegistry,
        *,
        current_agent: Callable[[CompiledAgent], Awaitable[CompiledAgent]] | None = None,
        prepare_runtime_capabilities: Callable[[CompiledAgent], Awaitable[Sequence[AbstractCapability[AgentContext[object]]]]] | None = None,
        runtime_capabilities: Sequence[AbstractCapability[AgentContext[object]]] = (),
        asset_sources: "Mapping[str, AssetStoreReader] | None" = None,
        metrics: MetricRecorder | None = None,
        workspace_factory: Callable[..., WorkspaceBackend] | None = None,
        tool_responses: ToolResponseFixture | None = None,
        canonical_memory_store: Callable[[str, str, str], MemoryStore] | None = None,
        output_preview_field: str | None = None,
        model_output_retry: ModelOutputRetryPolicy = ModelOutputRetryPolicy(),
    ) -> None:
        if not isinstance(skill_sources, SkillSourceRegistry):
            raise TypeError("skill_sources must be SkillSourceRegistry")
        self._skill_sources = skill_sources
        self._current_agent = current_agent
        self._prepare_runtime_capabilities = prepare_runtime_capabilities
        self._runtime_capabilities = tuple(runtime_capabilities)
        self._asset_sources = dict(asset_sources or {})
        self._metrics = metrics
        self._workspace_factory = workspace_factory
        self._tool_responses = tool_responses
        self._canonical_memory_store = canonical_memory_store
        self._output_preview_field = output_preview_field
        self._model_output_retry = model_output_retry

    async def capture_preload_skills(self, binding: AgentBinding) -> tuple[Mapping[str, JsonValue], ...]:
        """Capture preload roots inside the admitted Agent's configured scope.

        Execution admission owns principal authorization. Skill selection and
        filtering define the host-configured resource scope, not per-file ACLs.
        """
        selected = {item.id: item for item in binding.compiled_agent.skill_definitions}
        inputs: list[Mapping[str, JsonValue]] = []
        for skill_id in binding.compiled_agent.spec.preload_skills:
            definition = selected.get(skill_id)
            if definition is None or definition.source_ref is None or definition.source_ref.declaration is None:
                raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING,
                              safe_details={"kind": "skill", "id": skill_id})
            item = SkillInput(CapabilityRef("skill", skill_id, definition.spec.revision),
                              replace(definition.source_ref, resources=()))
            data = await item.read(self._skill_sources)
            try:
                captured = SkillDefinition(SkillSpec(skill_id, data.decode("utf-8"), revision=item.skill.revision), item.source)
            except UnicodeDecodeError as error:
                raise AIError(ErrorCode.ASSET_CODEC_UNKNOWN) from error
            if captured.model_content != definition.model_content:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "preload_skill_capture", "reason": "skill_model_content_mismatch"},
                )
            inputs.append(item.to_payload())
        return tuple(inputs)

    async def validate_preload_skill_inputs(
        self, binding: AgentBinding, inputs: Sequence[Mapping[str, JsonValue]],
    ) -> None:
        """Authorize a new imported context against the admitted selection.

        Caller-provided descriptors are never read. Existing execution recovery
        uses the already admitted context and must not call this live preflight.
        """
        supplied = tuple(SkillInput.from_payload(value).to_payload() for value in inputs)
        expected = await self.capture_preload_skills(binding)
        if supplied != expected:
            raise AIError(ErrorCode.BINDING_CONFLICT,
                          safe_details={"reason": "preload_skill_inputs_mismatch"})

    async def _load_preload_skills(self, scope: _AgentRunScope) -> tuple[SkillDefinition, ...]:
        context = scope.context.input_context
        raw = scope.preload_skill_inputs
        if raw is None:
            raw = () if context is None else context.preload_skills
        inputs = tuple(SkillInput.from_payload(value) for value in raw)
        if tuple(item.skill.id for item in inputs) != scope.binding.compiled_agent.spec.preload_skills:
            raise AIError(ErrorCode.BINDING_CONFLICT,
                          safe_details={"reason": "preload_skill_inputs_mismatch"})
        definitions: list[SkillDefinition] = []
        for item in inputs:
            data = await item.read(self._skill_sources)
            try:
                definition = SkillDefinition(SkillSpec(item.skill.id, data.decode("utf-8"), revision=item.skill.revision), item.source)
            except UnicodeDecodeError as error:
                raise AIError(ErrorCode.ASSET_CODEC_UNKNOWN) from error
            definitions.append(definition)
        return tuple(definitions)

    async def validate_recovery_inputs(
        self,
        binding: AgentBinding,
        tool_response_ref: AssetVersionRef | None,
    ) -> None:
        """Validate pinned tool responses before admitting another attempt."""
        await self._load_tool_responses(binding, tool_response_ref)

    async def _load_tool_responses(
        self,
        binding: AgentBinding,
        reference: AssetVersionRef | None,
    ) -> _ToolResponseManifest | None:
        if reference is not None:
            try:
                declared_fixture = _runtime_feature_policy(binding.compiled_agent.runtime_contributions).tool_responses
                if declared_fixture is None:
                    declared_fixture = self._tool_responses
                if declared_fixture is None:
                    raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
                fixture = await _load_tool_response_fixture(declared_fixture, reference)
                fixture.validate_servers(
                    binding.compiled_agent.mcp_servers,
                    binding.compiled_agent.mcp_policy,
                )
            except AIError as error:
                if error.code in {ErrorCode.STORAGE_INTEGRITY_ERROR, ErrorCode.STORAGE_VERSION_UNSUPPORTED}:
                    raise
                raise AIError(
                    ErrorCode.AGENT_BINDING_UNAVAILABLE,
                    safe_details={"reason": "tool_response_fixture_unavailable", "cause_code": error.code.value},
                ) from error
            return fixture
        if _runtime_feature_policy(binding.compiled_agent.runtime_contributions).tool_responses is not None:
            raise AIError(
                ErrorCode.BINDING_CONFLICT,
                "a tool response fixture cannot replace an admitted live execution",
            )
        return None

    def require_regenerable(
        self, binding: AgentBinding, *, canonical_step: bool = False,
        split_step: bool = False, native_subagents: bool = False,
    ) -> _RuntimeFeaturePolicy:
        compiled = binding.compiled_agent
        policy = _runtime_feature_policy(compiled.runtime_contributions)
        if policy.memory_scope is not None and (not canonical_step or self._canonical_memory_store is None):
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, "Canonical memory requires a coowned Step store")
        unsupported = [name for name, selected in (
            ("agent_capabilities", any(
                not canonical_step or split_step
                or (item.tool_members is None
                    and type(item.value) not in (ReferencedInputsCapability, ProviderMessagesCapability)
                    and not isinstance(item.value, ToolResultsCapability))
                for item in compiled.selected_capabilities
                if item.tool_members is not None or type(item.value) is not AgentCallCapability
            )),
            ("skills", compiled.skill_definitions and (not canonical_step or split_step)),
            ("mcp", compiled.mcp_servers and (not canonical_step or split_step)),
            ("subagents", compiled.selected_subagents and (
                not native_subagents or not canonical_step or split_step
            )),
            ("checkpoints", policy.session.checkpoints != canonical_step),
            ("tool_response_fixture", policy.tool_responses is not None),
        ) if selected]
        if unsupported:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={
                "field": "agent", "reason": "turn_agent_features_unsupported", "features": unsupported,
            })
        if compiled.selected_tools and not canonical_step:
            filesystems = tuple(item for item in policy.capabilities if type(item) is FileSystemCapability)
            if len(filesystems) != 1:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={
                    "field": "agent", "reason": "turn_tools_require_checkpoint_or_filesystem",
                })
            permissions = filesystems[0].workspace.policy.tool_permissions
            for tool in compiled.selected_tools:
                metadata = _bound_tool_metadata(tool)
                if (
                    tool.id not in _ORDINARY_WORKSPACE_TOOLS
                    or tool_class_from_metadata(metadata) != "filesystem.read"
                    or tool_effect_policy_from_metadata(metadata, require=True) != "none"
                    or tool.contract.get("kind", "function") != "function"
                    or tool.contract.get("defer_loading", False)
                    or permissions.decide(tool_name=tool.id, tool_class="filesystem.read") != "allow"
                ):
                    raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={
                        "field": "agent", "reason": "turn_tools_require_checkpoint_or_read_only",
                    })

        return policy

    async def execute_regenerable(
        self,
        *,
        binding: AgentBinding,
        context: AgentContext[object],
        prompt: UserPromptInput,
        history: list[ModelMessage],
        limits: PromptLimits,
        event_sink: EventSink,
        workspace: Workspace | None = None,
        repository_instructions: RepositoryInstructions | None = None,
        repository_instruction_boundary: RepositoryInstructionBoundary | None = None,
        thinking: ThinkingValue = None,
        streamed_output_bytes: int = 64 * 1024,
        native_step: "tuple[AtomicStepPersistence, ToolOperationBridge] | None" = None,
        attempt: _RegenerableAttemptState = _RegenerableAttemptState(),
        budget: RunBudgetContext | None = None,
        capture_trace: Callable[[StagingAgentRunStore], None] | None = None,
        mode: ExecutionMode = "run",
        planning: bool = False,
        plan_store: PlanningStore | None = None,
        preload_skill_inputs: tuple[Mapping[str, JsonValue], ...] = (),
        split_step: bool = False,
        native_subagent_leaf: _NativeSubagentLeaf | None = None,
        capture_compacted_context: bool = False,
        before_first_model_dispatch: Callable[[], Awaitable[None]] | None = None,
    ) -> AgentExecutionOutcome:
        """Run a plain turn with no durable recorder or execution handoff."""
        canonical_step, tool_operations = (None, None) if native_step is None else native_step
        generation = attempt.generation
        continuation = attempt.continuation
        deferred_tool_results = attempt.deferred_tool_results
        deferred_approvals = attempt.deferred_approvals
        output_retries_used = attempt.output_retries_used
        settled_native_subagents = attempt.settled_native_subagents
        previous_turn_interrupted = attempt.previous_turn_interrupted
        if context.session_id is None:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, "A regenerable turn requires a session")
        if streamed_output_bytes < 1:
            raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE, "No output capacity remains for this turn")
        if (canonical_step is None) != (tool_operations is None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if settled_native_subagents and (
            native_subagent_leaf is not None or generation < 2 or continuation is None or deferred_tool_results is None
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        policy = self.require_regenerable(
            binding, canonical_step=canonical_step is not None,
            split_step=split_step, native_subagents=(
                (native_subagent_leaf is not None or settled_native_subagents)
                and mode == "run" and not planning and budget is None
            ),
        )
        if planning and plan_store is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        from ._lossy_session_trace import BoundedTraceStaging

        staging = StagingAgentRunStore() if capture_trace is None else BoundedTraceStaging()
        store = RuntimeAgentRunStore(
            staging,
            conversation_archive=(InMemoryStepArchive(PersistenceDomain.CONVERSATION)
                                  if canonical_step is None else None),
            execution_archive=None,
        )
        if canonical_step is not None:
            store.bind_execution_persistence(
                context.execution_id, conversation=False, restart_checkpoints=True, durable_trace=False,
            )
        if continuation is not None and canonical_step is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        model_history = history if continuation is None else list(continuation)
        memory_store = None
        memory_names = MemoryCapability.select_tools(tuple(
            tool.id for tool in binding.compiled_agent.selected_tools
            if tool_class_from_metadata(_bound_tool_metadata(tool)) == "memory"
        ))
        memory_scope = policy.memory_scope
        if memory_scope is not None and memory_names:
            if self._canonical_memory_store is None:
                raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "agent_memory_attach", "reason": "canonical_memory_store_missing",
                })
            memory_store = self._canonical_memory_store(context.principal.tenant_id, context.execution_id, memory_scope)
            context = replace(context, memory_scope=memory_scope,
                              services=context.services.with_service(MEMORY_STORE, memory_store))
        await store.initialize()
        try:
            outcome = await self.execute(_AgentRunScope(
                binding=binding, context=context, workspace=workspace, limits=limits,
                execution_cwd=None, user_prompt=prompt if continuation is None else None, history=model_history,
                initial_context=LoadedModelContext(tuple(LoadedContextMessage(message, None) for message in model_history)),
                agent_conversation_id=context.session_id, run_store=store,
                agent_run_id=context.execution_id, agent_run_seq=generation,
                event_sink=event_sink, thinking=thinking, streamed_output_bytes=streamed_output_bytes,
                repository_instructions=repository_instructions, regenerable=canonical_step is None,
                session_feature_policy=policy,
                repository_instruction_boundary=repository_instruction_boundary,
                canonical_step=canonical_step, split_step=split_step, tool_operations=tool_operations,
                deferred_tool_results=deferred_tool_results,
                resume_pending_response=continuation is not None and deferred_tool_results is None,
                previous_turn_interrupted=previous_turn_interrupted,
                capture_compacted_context=capture_compacted_context,
                before_first_model_dispatch=before_first_model_dispatch,
                output_retries_used=output_retries_used, deferred_approvals=deferred_approvals, budget=budget,
                stage_session_trace=capture_trace is not None,
                tool_effects="read_only" if canonical_step is None else "live",
                mode=mode, planning=planning, preload_skill_inputs=preload_skill_inputs,
                plan_store_resolver=None if plan_store is None else lambda _ctx: plan_store,
                memory_tool_names=memory_names if memory_store is not None else (),
                subagent_available=native_subagent_leaf is not None,
                native_subagent_leaf=native_subagent_leaf,
            ))
            if isinstance(outcome, DeferredToolRequests) and canonical_step is None:
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "A regenerable turn cannot defer tool calls")
            return outcome
        finally:
            try:
                if capture_trace is not None and isinstance(staging, BoundedTraceStaging) and not staging.trace_discarded:
                    capture_trace(staging)
            finally:
                await store.preflight_close()
                if canonical_step is not None:
                    # Optional Trace has detached its batch, and Step owns durable receipts.
                    staging.release_agent_run_local(context.execution_id)
                await store.close()

    async def execute(self, scope: _AgentRunScope) -> AgentExecutionOutcome:
        binding = scope.binding
        selected = binding.binding_contract.selected
        if scope.context.selected_capabilities != selected:
            scope = replace(scope, context=replace(scope.context, selected_capabilities=selected))
        compiled_agent = binding.compiled_agent
        run_usage = RunUsage()
        configured_limits = compiled_agent.spec.usage_limits
        requests = None if configured_limits is None else configured_limits.model_requests
        tool_calls = None if configured_limits is None else configured_limits.tool_calls
        if scope.regenerable and compiled_agent.selected_tools:
            # The SDK checks the entire projected tool batch before executing it.
            requests = _ORDINARY_TOOL_TURN_LIMIT if requests is None else min(requests, _ORDINARY_TOOL_TURN_LIMIT)
            tool_calls = _ORDINARY_TOOL_TURN_LIMIT if tool_calls is None else min(tool_calls, _ORDINARY_TOOL_TURN_LIMIT)
        usage_limits = UsageLimits(
            cost_limit=None,
            request_limit=requests,
            tool_calls_limit=tool_calls,
            input_tokens_limit=None
            if configured_limits is None
            else configured_limits.input_tokens,
            output_tokens_limit=None
            if configured_limits is None
            else configured_limits.output_tokens,
            total_tokens_limit=None
            if configured_limits is None
            else configured_limits.total_tokens,
        )
        result: AgentExecutionOutcome | None = None
        primary_error: BaseException | None = None
        metric_started = monotonic_ns() if self._metrics is not None else None
        metric_id = uuid.uuid4().hex if self._metrics is not None else None
        try:
            try:
                result = await self._execute_with_workspace(
                    scope,
                    run_usage=run_usage,
                    usage_limits=usage_limits,
                )
                return result
            except asyncio.CancelledError as error:
                primary_error = error
                raise
            except AIError as error:
                mapped = _with_cleanup_diagnostic(
                    _failed_fallback_error(error, usage_limits=usage_limits, run_usage=run_usage), error,
                )
                primary_error = mapped
                if mapped is error:
                    raise
                raise mapped from error
            except Exception as error:
                mapped = _with_cleanup_diagnostic(
                    _execution_error(
                        error,
                        usage_limits=usage_limits,
                        run_usage=run_usage,
                    ),
                    error,
                )
                primary_error = mapped
                raise mapped from error
        finally:
            observation = self._capture_agent_run(
                scope,
                metric_id=metric_id,
                metric_started=metric_started,
                result=result,
                primary_error=primary_error,
            )
            try:
                if scope.usage_sink is not None:
                    usage = (
                        result.usage
                        if isinstance(result, AgentExecutionResult)
                        else _usage_metrics(run_usage)
                    )
                    try:
                        scope.usage_sink(usage)
                    except Exception:
                        if primary_error is None:
                            raise
                        _logger.error(
                            "usage sink failed after agent execution failure: step=%s",
                            scope.agent_run_id,
                            exc_info=False,
                        )
            finally:
                if (observation is not None and isinstance(result, AgentExecutionResult)
                        and scope.completed_metric_sink is not None):
                    # Capture correlation while this run still owns its metric
                    # context; let the Execution producer publish the result first.
                    if isinstance(self._metrics, MetricsService):
                        observation = self._metrics.capture(observation)
                    if observation is not None:
                        scope.completed_metric_sink(observation)
                else:
                    await self._record_agent_run(observation)

    def _capture_agent_run(
        self,
        scope: _AgentRunScope,
        *,
        metric_id: str | None,
        metric_started: int | None,
        result: AgentExecutionOutcome | None,
        primary_error: BaseException | None,
    ) -> Observation | None:
        if self._metrics is None or metric_id is None or metric_started is None:
            return
        if isinstance(primary_error, asyncio.CancelledError):
            status = "CANCELLED"
            error_code = None
        elif primary_error is not None:
            status = "FAILED"
            error_code = (
                primary_error.code.value
                if isinstance(primary_error, AIError)
                else ErrorCode.INTERNAL_ERROR.value
            )
        elif isinstance(result, DeferredToolRequests):
            status = "DEFERRED"
            error_code = None
        else:
            status = "SUCCEEDED"
            error_code = None
        correlation: dict[str, str | int] = {
            "execution_id": scope.context.execution_id,
            "agent_run_id": scope.agent_run_id,
        }
        if scope.context.session_id is not None:
            correlation["session_id"] = scope.context.session_id
        try:
            return Observation(
                version=1,
                observation_id=metric_id,
                kind="linktools.agent.run",
                occurred_at=datetime.now(timezone.utc),
                source_namespace=scope.context.namespace,
                tenant_id=scope.context.principal.tenant_id,
                status=status,
                error_code=error_code,
                correlation=correlation,
                dimensions={"agent_id": scope.binding.compiled_agent.spec.id},
                measurements=(
                    MetricMeasurement(
                        "latency_ns",
                        1,
                        monotonic_ns() - metric_started,
                    ),
                ),
            )
        except Exception:
            _logger.exception("agent metric observation rejected")

    async def _record_agent_run(self, observation: Observation | None) -> None:
        await record_metric_observation(self._metrics, observation, defer=True)

    async def _execute_with_workspace(
        self,
        scope: _AgentRunScope,
        *,
        run_usage: RunUsage,
        usage_limits: UsageLimits,
    ) -> AgentExecutionOutcome:
        skill_sources = self._skill_sources
        selected = tuple(
            candidate.id
            for candidate in scope.binding.compiled_agent.selected_tools
            if tool_class_from_metadata(_bound_tool_metadata(candidate))
            in {"filesystem.read", "filesystem.write", "shell"}
        )
        workspace = scope.workspace
        factory = self._workspace_factory
        # Session admission already rejects ToolResponses for this attempt.
        response_fixture = (None if scope.session_feature_policy is not None else
                            await self._load_tool_responses(scope.binding, scope.tool_response_ref))
        live_mcp_servers = (
            scope.binding.compiled_agent.mcp_servers
            if response_fixture is None else ()
        )
        has_stdio_mcp = any(
            server.transport == "stdio"
            for server in live_mcp_servers
        )
        current_skills = scope.binding.compiled_agent.skill_definitions
        preload_skills = await self._load_preload_skills(scope)
        scope = replace(scope, initial_skills=current_skills, preload_skills=preload_skills)
        session: WorkspaceBackend | None = None
        tool_cleanup: Callable[[bool], Awaitable[None]] | None = None

        def register_tool_cleanup(callback: Callable[[bool], Awaitable[None]]) -> None:
            nonlocal tool_cleanup
            tool_cleanup = callback

        execution_cwd = scope.execution_cwd

        async def open_workspace() -> WorkspaceBackend | None:
            nonlocal session
            if session is not None or factory is None:
                return session
            if workspace is None:
                if execution_cwd is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                                  safe_details={"reason": "sandbox_cwd_unavailable"})
                root = Path(execution_cwd)
            else:
                root = workspace.root
            candidate = factory(root, resources=skill_resources)
            if not isinstance(candidate, SupportsClose):
                raise AIError(ErrorCode.SANDBOX_UNAVAILABLE,
                              safe_details={"reason": "workspace_cleanup_required"})
            session = candidate
            await session.working_dir()
            return session

        scope = replace(scope, workspace_provider=open_workspace, register_tool_cleanup=register_tool_cleanup)
        primary_error: BaseException | None = None
        try:
            if factory is None:
                skill_resources: tuple[WorkspaceResource, ...] = ()
                resource_keys: Mapping[str, "str | None"] = {
                    skill.id: None
                    for skill in current_skills
                }
            else:
                skill_resources, resource_keys = await _skill_sandbox_resources(
                    current_skills,
                    self._asset_sources,
                )
            if factory is None and selected:
                raise AIError(ErrorCode.SANDBOX_UNAVAILABLE)
            if (
                factory is None
                or (
                    not selected
                    and not skill_resources
                    and not has_stdio_mcp
                )
            ):
                return await self._execute(
                    replace(
                        scope,
                        skill_resource_paths={
                            skill.id: None
                            for skill in current_skills
                        },
                        response_fixture=response_fixture,
                    ),
                    run_usage=run_usage,
                    usage_limits=usage_limits,
                    skill_sources=skill_sources,
                )
            await open_workspace()
            assert session is not None
            if any(resource_id is not None for resource_id in resource_keys.values()) and not isinstance(session, SupportsResources):
                raise AIError(ErrorCode.SANDBOX_UNAVAILABLE)
            resource_paths = {
                skill_id: None
                if resource_id is None
                else session.resource_path(resource_id)
                for skill_id, resource_id in resource_keys.items()
            }
            _logger.debug(
                "sandbox opened for agent run: "
                "step=%s tools=%s resources=%s",
                scope.agent_run_id,
                selected,
                tuple(resource_paths),
            )
            return await self._execute(
                replace(
                    scope,
                    workspace_backend=session,
                    skill_resource_paths=resource_paths,
                    response_fixture=response_fixture,
                ),
                run_usage=run_usage,
                usage_limits=usage_limits,
                skill_sources=skill_sources,
            )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            await _cleanup_agent_run_resources(
                session,
                primary_error,
                tool_cleanup=tool_cleanup,
            )


    async def _execute(
        self,
        scope: _AgentRunScope,
        *,
        run_usage: RunUsage,
        usage_limits: UsageLimits,
        skill_sources: SkillSourceRegistry,
    ) -> AgentExecutionOutcome:
        binding = scope.binding
        compiled_agent = binding.compiled_agent
        if await scope.run_store.get_agent_run(agent_run_id=scope.agent_run_id) is not None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        validate_model_inputs(compiled_agent.model, scope.user_prompt)
        validate_model_inputs(compiled_agent.model, scope.history)
        callbacks = RunCallbacks()
        for candidate in compiled_agent.selected_capabilities:
            if not isinstance(candidate.value, AbstractCapability):
                continue
            loaders = [leaf for leaf in runtime_feature_leaves(candidate.value)
                       if isinstance(leaf, ReferencedInputsCapability)]
            if len(loaders) > 1:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        if isinstance(compiled_agent.model, FallbackBinding):
            context = scope.context

            def prepare_candidate(candidate: ModelBinding) -> Model:
                if isinstance(candidate, FallbackBinding):
                    return candidate.materialize(prepare=prepare_candidate)
                return SummaryProviderModel(
                    candidate.materialize(), context=context,
                    referenced_inputs=callbacks.referenced_inputs,
                    binding=candidate, preserve_errors=True,
                )

            model = FallbackProviderModel(prepare_candidate(compiled_agent.model))
        else:
            model = SummaryProviderModel(
                compiled_agent.model.materialize(), context=scope.context,
                referenced_inputs=callbacks.referenced_inputs,
                binding=compiled_agent.model,
            )
        # Model cleanup must not replace cancellation or an established run failure.
        execution_error: BaseException | None = None
        try:
            async with model:
                try:
                    deferred_step_index: int | None = None

                    def record_deferred_step(step_index: int) -> None:
                        nonlocal deferred_step_index
                        if deferred_step_index is not None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "deferred_step_capture", "reason": "duplicate_deferred_step"},
                            )
                        deferred_step_index = step_index

                    interaction_high_water = await scope.run_store.model_interaction_count(
                        agent_run_id=scope.agent_run_id
                    )
                    model_journal = ModelRequestJournal(
                        source_namespace=scope.context.namespace,
                        tenant_id=scope.context.principal.tenant_id,
                        execution_id=scope.context.execution_id,
                        agent_run_id=scope.agent_run_id,
                        next_model_request_seq=interaction_high_water + 1,
                        producer_generation=scope.agent_run_seq if scope.canonical_step is not None else 1,
                    )
                    if scope.session_feature_policy is not None:
                        runtime_capabilities = scope.session_feature_policy.for_native_session(
                            stage_trace=scope.stage_session_trace,
                        )
                        if scope.canonical_step is not None:
                            runtime_capabilities = (*runtime_capabilities, scope.canonical_step)
                    else:
                        runtime_capabilities = (self._runtime_capabilities if self._prepare_runtime_capabilities is None
                                                else await self._prepare_runtime_capabilities(compiled_agent))
                    recorder = None
                    ephemeral_transcript = scope.canonical_step is not None

                    def register_recorder(value: AgentRunRecorder) -> None:
                        nonlocal recorder
                        recorder = value

                    agent, capabilities, run_context = await _materialize_agent(
                        scope,
                        collect_recorder=(
                            register_recorder if scope.capture_compacted_context or ephemeral_transcript else None
                        ),
                        model=model,
                        skill_sources=skill_sources,
                        current_agent=None if scope.regenerable else self._current_agent,
                        asset_sources=None if scope.regenerable else self._asset_sources,
                        deferred_pause_sink=record_deferred_step,
                        metrics=self._metrics,
                        runtime_capabilities=runtime_capabilities,
                        callbacks=callbacks,
                        model_journal=model_journal,
                        output_preview_field=self._output_preview_field,
                        model_output_retry=self._model_output_retry,
                    )
                    if scope.thinking is not None:
                        capabilities = (*capabilities, _thinking_capability(scope.thinking))
                    if scope.replace_history_system_prompt:
                        capabilities = (
                            *capabilities,
                            ReinjectRuntimeSystemPrompt(),
                        )
                    _logger.debug(
                        "agent execution started: agent=%s revision=%s step=%s "
                        "mode=%s planning=%s thinking=%s selected_tools=%s",
                        compiled_agent.spec.id,
                        compiled_agent.spec.revision,
                        scope.agent_run_id,
                        scope.mode,
                        scope.planning,
                        scope.thinking,
                        len(compiled_agent.selected_tools),
                    )
                    user_prompt = scope.user_prompt
                    deferred_kwargs: dict[str, object] = {}
                    if scope.deferred_tool_results is not None:
                        deferred_kwargs["deferred_tool_results"] = rehydrate_deferred_tool_results(
                            scope.deferred_tool_results
                        )
                    primary_error: BaseException | None = None
                    try:
                        final_result = await agent.run(
                            user_prompt,
                            deps=run_context,
                            instructions=("The previous turn was interrupted. Its results were not confirmed."
                                          if scope.previous_turn_interrupted else None),
                            message_history=(
                                without_history_system_prompts(scope.history)
                                if scope.replace_history_system_prompt else scope.history
                            ) or None,
                            conversation_id=scope.agent_conversation_id,
                            run_id=(None if scope.canonical_step is not None and user_prompt is None
                                    else scope.agent_run_id),
                            usage_limits=usage_limits,
                            usage=run_usage,
                            capabilities=capabilities,
                            workspace=scope.workspace_backend,
                            **deferred_kwargs,
                        )
                        output = final_result.output
                        if isinstance(output, DeferredToolRequests):
                            if deferred_step_index is None:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "deferred_step_capture", "reason": "deferred_requests_missing_step"},
                                )
                            _validate_deferred_requests(output)
                            return output
                        run = await scope.run_store.get_agent_run(agent_run_id=scope.agent_run_id)
                        if scope.regenerable:
                            # Trace is optional for Step-off Session turns and
                            # does not own their authoritative conversation.
                            checkpoint = None
                        elif scope.canonical_step is not None:
                            checkpoint = await scope.canonical_step.store.latest_snapshot(run_id=scope.agent_run_id)
                        else:
                            checkpoint = (await scope.run_store.checkpoint_persistence.reader.latest_snapshot(run_id=scope.agent_run_id)
                                      if isinstance(scope.run_store, RuntimeAgentRunStore)
                                      and scope.run_store.execution_persistence(scope.agent_run_id)[1]
                                      else await scope.run_store.latest_checkpoint(agent_run_id=scope.agent_run_id))
                        operations = (
                            ()
                            if scope.tool_operations is None
                            else await scope.tool_operations.list_operations()
                        )
                        unresolved = tuple(
                            operation
                            for operation in operations
                            if operation.status
                            not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}
                            and not (scope.canonical_step is not None
                                     and isinstance(scope.tool_operations, RuntimeToolOperationBridge)
                                     and scope.tool_operations.reported_interruption(operation))
                        )
                        requires_checkpoint = not scope.regenerable and (
                            not isinstance(scope.run_store, RuntimeAgentRunStore)
                            or any(scope.run_store.execution_persistence(scope.agent_run_id))
                        )
                        if (
                            run is None
                            or (requires_checkpoint and checkpoint is None)
                            or unresolved
                            or run.agent_conversation_id != scope.agent_conversation_id
                        ):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "execution_checkpoint", "reason": "run_checkpoint_or_conversation_mismatch"},
                            )
                        if binding.output_binding.mode == "text":
                            if not isinstance(output, AssistantTextOutput):
                                raise AIError(
                                    ErrorCode.OUTPUT_VALIDATION_FAILED,
                                    safe_details={"phase": "agent_output", "reason": "text_output_type_mismatch"},
                                )
                            output_payload: object = output.model_dump(mode="json")
                        elif isinstance(output, Mapping):
                            output_payload = dict(output)
                        else:
                            raise AIError(
                                ErrorCode.OUTPUT_VALIDATION_FAILED,
                                safe_details={"phase": "agent_output", "reason": "structured_output_not_mapping"},
                            )
                        try:
                            payload = normalize_json_value(output_payload)
                        except (TypeError, ValueError) as error:
                            raise AIError(
                                ErrorCode.OUTPUT_VALIDATION_FAILED,
                                retryable=False,
                                safe_details={"phase": "agent_output", "reason": "output_not_json_compatible"},
                            ) from error
                        binding.output_binding.validate_payload(payload)
                        usage = _usage_metrics(run_usage)
                        messages = final_result.all_messages()
                        compacted = None
                        if scope.capture_compacted_context and recorder is not None and recorder.projected_context_messages:
                            summaries = session_compaction_summaries(recorder.projected_context_messages)
                            prior = session_compaction_summaries(scope.history) if summaries else ()
                            if any(part not in prior for part in summaries):
                                projected, _ = recorder.checkpoint_context(messages)
                                # Harness emits the summary as an adjacent request; the
                                # model runner already normalizes it into the next request.
                                # Store that same canonical boundary for exact-prefix checks.
                                if (len(projected) >= 2 and isinstance(first := projected[0], ModelRequest)
                                        and isinstance(second := projected[1], ModelRequest)
                                        and tuple(first.parts) == session_compaction_summaries((first,))):
                                    projected = [replace(second, parts=[*first.parts, *second.parts]), *projected[2:]]
                                compacted = tuple(projected)
                        return AgentExecutionResult(scope.agent_run_id, payload, messages, usage, compacted)
                    except BaseException as error:
                        primary_error = error
                        raise
                    finally:
                        if ephemeral_transcript and recorder is not None:
                            recorder.release_transcript()
                except BaseException as error:
                    execution_error = error
                    raise
        except BaseException as cleanup_error:
            if execution_error is not None and cleanup_error is not execution_error:
                raise execution_error from cleanup_error
            raise


async def _close_workspace_backend(session: WorkspaceBackend) -> None:
    try:
        if not isinstance(session, SupportsClose):
            raise AIError(
                ErrorCode.SANDBOX_CLEANUP_FAILED,
                safe_details={"phase": "sandbox_cleanup", "reason": "workspace_close_not_supported"},
            )
        await session.close()
    except asyncio.CancelledError:
        raise
    except AIError as error:
        if error.code is ErrorCode.SANDBOX_CLEANUP_FAILED:
            raise
        raise AIError(
            ErrorCode.SANDBOX_CLEANUP_FAILED,
            safe_details={"phase": "sandbox_cleanup", "reason": "workspace_close_rejected"},
        ) from error
    except BaseException as error:
        raise AIError(
            ErrorCode.SANDBOX_CLEANUP_FAILED,
            safe_details={"phase": "sandbox_cleanup", "reason": "workspace_close_failed"},
        ) from error


async def _skill_sandbox_resources(
    skills: Sequence[SkillDefinition],
    asset_readers: Mapping[str, AssetStoreReader],
) -> tuple[
    tuple[WorkspaceResource, ...],
    Mapping[str, "str | None"],
]:
    resources: dict[str, WorkspaceResource] = {}
    resource_keys: dict[str, str | None] = {}
    for skill in skills:
        source_ref = skill.source_ref
        if source_ref is None:
            continue
        resource_keys[skill.id] = None
        reader = asset_readers.get(source_ref.source_id)
        if reader is None:
            raise AIError(
                ErrorCode.CAPABILITY_REQUIRED_MISSING,
                safe_details={
                    "kind": "skill_asset_source",
                    "source_id": source_ref.source_id,
                },
            )
        resource = await WorkspaceResource.from_asset_versions(
            skill.id,
            reader,
            {item.path: item.asset for item in source_ref.resources},
            executable_bits={
                item.path: item.executable_bits
                for item in source_ref.resources
            },
        )
        if resource is None:
            continue
        existing = resources.get(skill.id)
        if existing is not None and existing != resource:
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        resources[skill.id] = resource
        resource_keys[skill.id] = skill.id
    ordered = tuple(resources[key] for key in sorted(resources))
    return ordered, resource_keys


async def _cleanup_agent_run_resources(
    session: "WorkspaceBackend | None",
    primary_error: BaseException | None,
    *,
    materializer: AssetMaterializer | None = None,
    tool_cleanup: Callable[[bool], Awaitable[None]] | None = None,
) -> None:
    cleanup_error: BaseException | None = None
    if session is not None:
        try:
            await _close_workspace_backend(session)
        except BaseException as error:
            cleanup_error = error
    if tool_cleanup is not None:
        try:
            await tool_cleanup(session is not None and cleanup_error is None)
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
    if (
        materializer is not None
        and cleanup_error is None
        and (session is not None or not _has_process_cleanup_failure(primary_error))
    ):
        try:
            await materializer.close()
        except BaseException as error:
            cleanup_error = error
    if cleanup_error is not None:
        if primary_error is not None and cleanup_error is not primary_error:
            raise primary_error from cleanup_error
        raise cleanup_error


def _has_process_cleanup_failure(error: BaseException | None) -> bool:
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, AIError) and error.code in {
            ErrorCode.MCP_CLEANUP_FAILED, ErrorCode.SANDBOX_CLEANUP_FAILED,
        }:
            return True
        error = error.__cause__ or error.__context__
    return False


def _validate_deferred_requests(requests: DeferredToolRequests) -> None:
    calls = (*requests.approvals, *requests.calls)
    ids = tuple(call.tool_call_id for call in calls)
    if not calls or len(ids) != len(set(ids)) or any(not value for value in ids):
        raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT)
    if set(requests.metadata) - set(ids):
        raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT)
    try:
        for call in calls:
            if not call.tool_name or not isinstance(call.args_as_dict(), dict):
                raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT)
            normalize_json_value(call.args_as_dict())
        normalize_json_value(requests.metadata)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT) from error


class _RunCapabilities(StepBoundaryCapabilities[AgentContext[object]]):
    """Place Runtime boundaries around the resolved native capability instances."""

    async def for_run(
        self, ctx: PydanticRunContext[AgentContext[object]],
    ) -> AbstractCapability[AgentContext[object]]:
        resolved = await super().for_run(ctx)

        def bind(capability: AbstractCapability[AgentContext[object]]) -> AbstractCapability[AgentContext[object]]:
            if isinstance(capability, ModelObservationCapability):
                return capability.with_request_ordering((resolved,))
            return capability

        rebound = resolved.visit_and_replace(bind)
        if rebound is None:
            raise RuntimeError("native run composition removed its capabilities")
        return rebound


@dataclass
class _RegisteredCapability(WrapperCapability[AgentContext[object]]):
    toolset: AbstractToolset[AgentContext[object]] | None

    def get_toolset(self) -> AbstractToolset[AgentContext[object]] | None:
        return self.toolset


@dataclass
class _DelegationNameToolset(WrapperToolset[AgentContext[object]]):
    check: Callable[[Collection[str]], None]

    @property
    def id(self) -> str | None:
        return self.wrapped.id

    async def get_tools(
        self, ctx: PydanticRunContext[AgentContext[object]],
    ) -> dict[str, ToolsetTool[AgentContext[object]]]:
        tools = await super().get_tools(ctx)
        self.check(tools)
        return tools


@dataclass
class _DelegationNameCapability(WrapperCapability[AgentContext[object]]):
    check: Callable[[Collection[str]], None]

    def get_ordering(self) -> CapabilityOrdering | None:
        return self.wrapped.get_ordering()

    def get_toolset(self) -> AbstractToolset[AgentContext[object]] | None:
        toolset = self.wrapped.get_toolset()
        if toolset is None:
            return None
        if not isinstance(toolset, AbstractToolset):
            toolset = DynamicToolset(toolset_func=toolset)
        return _DelegationNameToolset(toolset, self.check)


async def _materialize_agent(
    scope: _AgentRunScope,
    *,
    model: Model,
    skill_sources: SkillSourceRegistry,
    deferred_pause_sink: Callable[[int], None],
    metrics: MetricRecorder | None,
    callbacks: RunCallbacks,
    runtime_capabilities: Sequence[AbstractCapability[AgentContext[object]]],
    model_journal: ModelRequestJournal,
    model_output_retry: ModelOutputRetryPolicy,
    current_agent: Callable[[CompiledAgent], Awaitable[CompiledAgent]] | None = None,
    asset_sources: Mapping[str, AssetStoreReader] | None = None,
    collect_recorder: Callable[[AgentRunRecorder], None] | None = None,
    output_preview_field: str | None = None,
) -> tuple[
    PydanticAgent[AgentContext[object], object],
    tuple[AbstractCapability[AgentContext[object]], ...],
    AgentContext[object],
]:
    compiled_agent = scope.binding.compiled_agent
    if scope.output_retries_used > compiled_agent.spec.output_retries:
        raise AIError(
            ErrorCode.MODEL_RESPONSE_INVALID,
            retryable=False,
            safe_details={
                "phase": "output_retry",
                "reason": "output_retry_budget_exhausted",
                "retries_used": scope.output_retries_used,
                "retry_limit": compiled_agent.spec.output_retries,
            },
        )
    repository_boundary = scope.repository_instruction_boundary
    workspace_names: list[str] = []
    workspace_descriptors: dict[str, ManagedToolDescriptor] = {}
    compaction_policy = CompactionPolicy()
    for candidate in compiled_agent.selected_tools:
        metadata = _bound_tool_metadata(candidate)
        tool_class = tool_class_from_metadata(metadata)
        if tool_class is None:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        if tool_class in {"business", "memory"}:
            continue
        elif tool_class in {
            "filesystem.read",
            "filesystem.write",
            "shell",
        }:
            workspace_names.append(candidate.id)
            workspace_descriptors[candidate.id] = replace(
                managed_tool_descriptor_from_metadata(metadata),
                capability_ref=CapabilityRef("tool", candidate.id, candidate.revision),
            )
        else:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)

    deferred_approvals = scope.deferred_approvals
    deferred_capability_refs = scope.deferred_capability_refs

    def observe_tool_validation(call: ToolCallPart, tool_def: ToolDefinition) -> None:
        # Native validation wrappers can skip their inner validation lifecycle.
        reference = tool_capability_ref(tool_def)
        for pending in deferred_approvals:
            if pending.tool_call_id == call.tool_call_id and pending.capability_ref is not None:
                if pending.tool_name != tool_def.name or pending.capability_ref != reference:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                                  safe_details={"reason": "deferred_tool_capability_unavailable"})
                break
        if reference is not None:
            deferred_capability_refs[call.tool_call_id] = reference
        else:
            deferred_capability_refs.pop(call.tool_call_id, None)

    split_approval = scope.tool_operations
    capabilities: list[AbstractCapability[AgentContext[object]]] = [
        PydanticToolControlCapability(
            before_validate=observe_tool_validation,
            _after_validate=(split_approval._capture_split_approval
                             if isinstance(split_approval, RuntimeToolOperationBridge)
                             and split_approval._split_approval_ref is not None
                             and split_approval._producer_generation == 1 else None),
        ), RunCallbackScope(callbacks),
        BindReferencedInputOrigins(),
    ]
    tool_metrics = (
        None if metrics is None else ToolMetricContext(
            metrics, source_namespace=scope.context.namespace,
            tenant_id=scope.context.principal.tenant_id, execution_id=scope.context.execution_id,
            session_id=scope.context.session_id, agent_run_id=scope.agent_run_id,
            agent_id=compiled_agent.spec.id,
        )
    )
    delegation_names: tuple[str, ...] = ()

    def check_delegation_tool_conflicts(tool_names: Collection[str]) -> None:
        for name in delegation_names:
            if name in tool_names:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={
                    "phase": "subagent_configuration", "tool_name": name,
                })

    selected_tools = {candidate.id: candidate for candidate in compiled_agent.selected_tools}
    available_tools = {name for name, candidate in selected_tools.items() if not candidate.contract.get("defer_loading")}
    owned_tools: set[str] = set()
    tool_prompt = ToolPrompt()
    for candidate in compiled_agent.selected_capabilities:
        if not isinstance(candidate.value, AbstractCapability):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        capability = candidate.value
        if scope.regenerable and candidate.tool_members is None and type(capability) is AgentCallCapability:
            continue
        tool_prompt.collect(
            capability, available=available_tools if not candidate.contract["defer_loading"] else frozenset(),
        )
        if candidate.tool_members is None:
            bound = bind_run_callbacks(
                capability, CapabilityRef("capability", candidate.id, candidate.revision), callbacks,
            )
            if scope.subagent_available and scope.binding.binding_contract.subagents:
                bound = _DelegationNameCapability(bound, check_delegation_tool_conflicts)
            capabilities.append(bound)
        else:
            if scope.canonical_step is None:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={
                    "field": "agent", "reason": "registered_capability_requires_session_checkpoint",
                })
            owned_tools.update(ref.id for ref in candidate.tool_members)
            toolset = create_business_toolset(
                tuple(selected_tools[ref.id] for ref in candidate.tool_members),
                id=candidate.id, tool_operations=scope.tool_operations, tool_metrics=tool_metrics,
                budget=scope.budget, tool_effects=scope.tool_effects, result_callbacks=callbacks,
                reserved_tool_names=scope.memory_tool_names, manage_approval=True,
            )
            capabilities.append(_RegisteredCapability(
                capability, toolset, id=candidate.id,
                defer_loading=bool(candidate.contract["defer_loading"]),
            ))

    async def current_skills() -> tuple[SkillDefinition, ...]:
        current = compiled_agent if current_agent is None else await current_agent(compiled_agent)
        return current.skill_definitions

    if not scope.regenerable and (scope.preload_skills or compiled_agent.spec.allow_skills and
                                  (compiled_agent.skill_definitions or asset_sources)):
        initial_skills = compiled_agent.skill_definitions if scope.initial_skills is None else scope.initial_skills
        skill_capability = SkillCapability(
            initial_skills,
            skill_sources,
            resource_paths=scope.skill_resource_paths,
            discover=None if current_agent is None else current_skills,
            preload_skills=scope.preload_skills,
            mounted_resources={
                skill.id: skill.source_ref
                for skill in initial_skills
                if skill.source_ref is not None
            },
        )
        tool_prompt.collect(skill_capability)
        capabilities.append(skill_capability)

    if any(tool_class_from_metadata(_bound_tool_metadata(candidate)) != "shell"
           for candidate in compiled_agent.selected_tools if candidate.id in workspace_names) and scope.workspace is None:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    if repository_boundary is not None or scope.repository_instructions is not None:
        capabilities.append(
            _RepositoryInstructionCapability(
                scope.repository_instructions,
                repository_boundary,
            )
        )

    prepare_tools = _plan_mode_prepare(
        plan_mode=scope.mode == "plan",
        compaction_policy=compaction_policy,
    )
    capabilities.append(
        PrepareTools(
            prepare_tools,
            id=(
                "linktools.plan-mode"
                if scope.mode == "plan"
                else "linktools.tool-control"
            ),
        )
    )

    run_store = scope.run_store
    agent_run_id = scope.agent_run_id
    execution_id = scope.context.execution_id
    history_producer_generation = scope.history_producer_generation

    async def commit_history_boundary() -> None:
        if isinstance(run_store, RuntimeAgentRunStore):
            await run_store.flush_execution_projection(
                agent_run_id,
                execution_id=execution_id,
                producer_generation=history_producer_generation,
                deferred=True,
            )

    async def save_checkpoint(checkpoint: AgentRunCheckpoint) -> None:
        if isinstance(run_store, RuntimeAgentRunStore):
            await run_store.save_checkpoint(
                checkpoint,
                execution_id=execution_id,
                producer_generation=history_producer_generation,
            )
        else:
            await run_store.save_checkpoint(
                checkpoint, execution_id=execution_id,
            )

    if tool_metrics is not None:
        capabilities.append(ToolMetricsCapability(tool_metrics))
    if scope.budget is not None:
        capabilities.append(RunBudgetCapability(scope.budget))

    tool_effects = scope.tool_effects
    tool_operations = scope.tool_operations
    budget = scope.budget

    workspace_permissions = None if scope.workspace is None else scope.workspace.policy.tool_permissions
    workspace_backend = scope.workspace_backend
    services = scope.context.services
    workspace_limits = scope.limits
    workspace_bounded_previews = scope.regenerable

    raw_toolsets: list[AbstractToolset[AgentContext[object]]] = []
    def wrap_workspace_toolset(
        toolset: AbstractToolset[AgentContext[object]],
    ) -> AbstractToolset[AgentContext[object]]:
        return BoundaryToolset(
            (toolset,), workspace_descriptors, id="linktools.workspace",
            permission_policy=workspace_permissions,
            tool_effects=tool_effects,
            workspace_backend=workspace_backend,
            tool_operations=tool_operations, tool_metrics=tool_metrics,
            budget=budget, repository_boundary=repository_boundary,
            result_callbacks=callbacks,
        )

    subagent_declaration: SubagentCapability | None = None

    def configure_runtime_capability(
        capability: AbstractCapability[AgentContext[object]],
    ) -> AbstractCapability[AgentContext[object]] | None:
        nonlocal services, subagent_declaration
        if isinstance(capability, SubagentCapability) and capability.is_runtime_declaration:
            if subagent_declaration is not None:
                ids = (subagent_declaration.id, capability.id)
                raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={
                    "phase": "subagent_configuration",
                    "reason": "multiple_subagent_declarations",
                    "capability_ids": sorted(identity for identity in ids if identity is not None),
                })
            subagent_declaration = capability
            return None
        if isinstance(capability, WrapperCapability):
            wrapped = capability.wrapped.visit_and_replace(configure_runtime_capability)
            if wrapped is None:
                return None
            if wrapped is capability.wrapped:
                return capability
            rebound = copy(capability)
            rebound.wrapped = wrapped
            return rebound
        if isinstance(capability, ShellCapability):
            names = {tool.name for tool in capability.tool_definitions()}
            selected = [name for name in workspace_names if name in names]
            if selected:
                if not isinstance(workspace_backend, SupportsCommandJobs):
                    raise AIError(ErrorCode.SANDBOX_UNAVAILABLE,
                                  safe_details={"reason": "workspace_command_jobs_required"})
                services = services.with_service(COMMAND_JOBS, workspace_backend)
            return capability.for_runtime(selected, wrap_toolset=wrap_workspace_toolset)
        if isinstance(capability, FileSystemCapability):
            names = {tool.name for tool in capability.tool_definitions()}
            selected = [name for name in workspace_names if name in names]
            if selected and workspace_backend is not None:
                services = services.with_service(FILE_TOOLS, workspace_backend)
            return capability.for_runtime(
                selected,
                limits=workspace_limits,
                model_binding=compiled_agent.model, bounded_previews=workspace_bounded_previews,
                wrap_toolset=wrap_workspace_toolset,
            )
        return capability

    bound_runtime_capabilities = tuple(
        bound for template in runtime_capabilities
        if (bound := template.visit_and_replace(configure_runtime_capability)) is not None
    )
    if scope.subagent_available and scope.binding.binding_contract.subagents:
        parent_spec = scope.binding.binding_contract.agent_spec
        native_leaf = scope.native_subagent_leaf
        delegate = scope.subagent_delegate
        wrap = None
        if native_leaf is not None:
            delegate = _require_claimed_subagent

            def wrap(capability, toolset):
                names = capability.delegation_tool_names
                leaf = native_leaf(capability)
                return BoundaryToolset(
                    (toolset,), {
                        "list_subagents": ManagedToolDescriptor("none", "none", "business"),
                        **{name: ManagedToolDescriptor("tool_operation", "non_replay_safe", "business")
                           for name in names},
                    }, id=capability.id, tool_operations=tool_operations, tool_metrics=tool_metrics,
                    tool_effects=tool_effects, budget=budget, result_callbacks=callbacks,
                    claimed_leaves=dict.fromkeys(names, leaf),
                )

        if delegate is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        subagent_capability = (subagent_declaration or SubagentCapability()).for_runtime(
            scope.binding.binding_contract.subagents, delegate, descriptions=scope.subagent_descriptions,
            default_ref=(SubagentRef("agent", parent_spec.id, revision=parent_spec.revision)
                         if parent_spec.input_schema is None else None),
            input_schemas={
                child.agent_spec.id: child.agent_spec.input_schema
                for child in scope.binding.binding_contract.subagent_bindings
                if child.agent_spec.input_schema is not None
            }, wrap_toolset=wrap,
        )
        delegation_names = subagent_capability.delegation_tool_names
        check_delegation_tool_conflicts(selected_tools)
        tool_prompt.collect(subagent_capability)
        capabilities.append(subagent_capability)

    run_recorder = AgentRunRecorder(
        scope.run_store,
        execution_id=scope.context.execution_id,
        agent_run_id=scope.agent_run_id,
        initial_messages=scope.history,
        initial_context=scope.initial_context,
        initial_attachments=scope.initial_attachments,
        delegation_tool_names=delegation_names,
        history_boundary=commit_history_boundary,
        checkpoint_sink=save_checkpoint,
        checkpoint_sink_accepts_frozen=type(scope.run_store) is RuntimeAgentRunStore,
        capture_interactions=scope.stage_session_trace or not (scope.regenerable or scope.canonical_step is not None),
    )
    for capability in bound_runtime_capabilities:
        tool_prompt.collect(capability, available=available_tools)
    if tool_prompt.has_contributions:
        capabilities.append(ToolPromptCapability(tool_prompt))
    native_turn = scope.canonical_step is not None

    async def current_tools() -> CompiledAgent:
        # Native Step keeps the admitted tool registry; only skills can rediscover.
        if native_turn or current_agent is None:
            return compiled_agent
        current = await current_agent(compiled_agent)
        if delegation_names:
            check_delegation_tool_conflicts({candidate.id for candidate in current.selected_tools})
        return current

    if not scope.regenerable:
        raw_toolsets.append(create_current_toolset(
            current_tools, asset_readers={} if asset_sources is None else asset_sources,
            workspace_backend=scope.workspace_backend, workspace_provider=scope.workspace_provider,
            register_cleanup=scope.register_tool_cleanup, tool_operations=scope.tool_operations,
            tool_metrics=tool_metrics, budget=scope.budget, tool_effects=scope.tool_effects, input_limits=scope.limits,
            response_fixture=scope.response_fixture, result_callbacks=callbacks,
            reserved_tool_names=scope.memory_tool_names, owned_tool_names=frozenset(owned_tools),
            manage_approval=scope.canonical_step is not None and not scope.split_step,
        ))
    event_sink = scope.event_sink

    async def publish_model_request_event(
        event_type: ExecutionEventType,
        payload: JsonValue,
    ) -> None:
        if event_sink is not None:
            await event_sink(DurableBoundary(event_type, payload))

    async def commit_model_boundary(model: Model) -> Model:
        if (isinstance(run_store, RuntimeAgentRunStore)
                and run_store.can_join_step_projection(agent_run_id)):
            dispatched = await AtomicStepPersistence.publish_model_boundary(model)
            if dispatched is not None:
                return dispatched
        await run_recorder.commit_history_boundary()
        return model

    model_observation_kwargs = dict(
        source_namespace=scope.context.namespace,
        tenant_id=scope.context.principal.tenant_id,
        execution_id=scope.context.execution_id,
        agent_run_seq=scope.agent_run_seq,
        session_id=scope.context.session_id,
        agent_run_id=scope.agent_run_id,
        agent_id=compiled_agent.spec.id,
        journal=model_journal,
        interaction_recorder=run_recorder,
        event_sink=publish_model_request_event,
        model_boundary=commit_model_boundary,
        before_first_model_dispatch=scope.before_first_model_dispatch,
        budget=scope.budget,
        request_wrapped_by=(SkillCapability,),
        # The Session staging limit applies after transport capture.
        allow_http_bodies=not scope.stage_session_trace,
    )
    model_observation = (
        ModelObservationCapability(None, **model_observation_kwargs)
        if metrics is None
        else ModelObservationCapability(metrics, **model_observation_kwargs)
    )
    capabilities.append(model_observation)
    initial_history_count = len(without_history_system_prompts(scope.history)
                                if scope.replace_history_system_prompt else scope.history)
    runtime_policy = scope.session_feature_policy or _runtime_feature_policy(compiled_agent.runtime_contributions)
    if (scope.context.memory_scope is not None and scope.memory_tool_names
            and services.get(MEMORY_STORE) is None):
        raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
    platform, trace_runs = await compose_platform_capabilities(
        runtime_capabilities=bound_runtime_capabilities,
        retain_history=compiled_agent.retain_history,
        capability_revisions=runtime_policy.capability_revisions,
        initial_output_retries_used=scope.output_retries_used,
        transcript_start=(scope.run_store.checkpoint_transcript_start(
            scope.agent_run_id, initial_history_count=initial_history_count,
        ) if isinstance(scope.run_store, RuntimeAgentRunStore) else initial_history_count),
        tool_operations=scope.tool_operations,
        agent_id=compiled_agent.spec.id,
        agent_run_id=scope.agent_run_id,
        execution_id=scope.context.execution_id,
        agent_run_seq=scope.agent_run_seq,
        history_id=scope.history_id,
        memory_scope=scope.context.memory_scope,
        run_store=scope.run_store,
        tool_policy=scope.memory_tool_names,
        tool_effects=scope.tool_effects,
        compaction_policy=compaction_policy,
        limits=scope.limits,
        planning=scope.planning,
        context_target_tokens=scope.context_target_tokens,
        parent_agent_run_id=scope.parent_agent_run_id,
        plan_store_resolver=scope.plan_store_resolver,
        deferred_pause_sink=deferred_pause_sink,
        deferred_capability_refs=scope.deferred_capability_refs,
        model_journal=model_journal,
        model_request_recorder=model_observation.record_external_model_request,
        recorder=run_recorder,
        callbacks=callbacks,
        stage_session_trace=scope.stage_session_trace,
        budget=scope.budget,
    )
    if any(type(leaf) is AtomicStepPersistence and leaf.capture_frontier
           for capability in platform for leaf in runtime_feature_leaves(capability)):
        # Resumed checkpoints still need dispatch and tool safeguards when disabled.
        capabilities.append(OutputLimitCorrection(
            model_output_retry, resume_pending_response=scope.resume_pending_response,
        ))

    existing_ids: set[str] = set()

    def register_capability_id(capability: AbstractCapability[object]) -> None:
        if capability.id is not None:
            if capability.id in existing_ids:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            existing_ids.add(capability.id)

    for capability in (*capabilities, *platform):
        capability.apply(register_capability_id)
    capabilities.extend(
        _DelegationNameCapability(capability, check_delegation_tool_conflicts)
        if delegation_names else capability
        for capability in platform
    )

    business_output_type: object
    if scope.binding.output_binding.mode == "text":
        business_output_type = TextOutput(_assistant_text_output)
    elif scope.regenerable or scope.canonical_step is not None:
        business_output_type = ToolOutput(scope.binding.output_type, name=CANONICAL_OUTPUT_TOOL_NAME)
    else:
        business_output_type = scope.binding.output_type
    output_type: object = [business_output_type, DeferredToolRequests]
    base_instructions = "\n".join(compiled_agent.spec.instructions)
    runtime_instructions: list[Any] = []
    if base_instructions:
        runtime_instructions.append(base_instructions)
    agent = PydanticAgent(
        model,
        name=compiled_agent.spec.id,
        system_prompt=compiled_agent.spec.system_prompt if compiled_agent.spec.system_prompt != "" else (),
        instructions=runtime_instructions,
        output_type=output_type,
        deps_type=AgentContext,
        retries={
            "tools": compiled_agent.spec.tool_retries,
            "output": compiled_agent.spec.output_retries - scope.output_retries_used,
        },
        toolsets=tuple(raw_toolsets),
    )
    capabilities.append(
        _event_stream_capability(
            scope.event_sink, run_recorder, scope.agent_run_seq, scope.tool_operations,
            streamed_output_bytes=scope.streamed_output_bytes,
            delegation_tool_names=delegation_names,
            output_preview=None if scope.parent_agent_run_id is not None or scope.context.parent_execution_id is not None else OutputPreview.from_binding(
                scope.binding.output_binding,
                output_preview_field,
            ),
        )
    )
    if collect_recorder is not None:
        collect_recorder(run_recorder)
    if trace_runs:
        services = services.with_service(TRACE_RUNS, trace_runs)
    context = replace(scope.context, services=services) if services is not scope.context.services else scope.context
    return agent, (_RunCapabilities(capabilities),), context


def _bound_tool_metadata(
    candidate: "CapabilityContribution[object]",
) -> Mapping[str, object]:
    contract = candidate.contract
    metadata = contract.get("metadata")
    if not isinstance(metadata, Mapping):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
    validate_tool_metadata(
        metadata,
        require_effect_policy=True,
        require_tool_class=True,
    )
    return metadata


def _plan_mode_prepare(
    *,
    plan_mode: bool,
    compaction_policy: CompactionPolicy | None = None,
) -> Callable[[PydanticRunContext[AgentContext[object]], list[ToolDefinition]], Any]:
    async def prepare(
        _ctx: PydanticRunContext[AgentContext[object]],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        if compaction_policy is not None:
            keep_result_tools: set[str] = set()
            context_dedupe_by_tool: dict[str, str] = {}
            for tool_def in tool_defs:
                metadata = tool_def.metadata
                validate_tool_metadata(metadata)
                if (
                    tool_def.tool_kind in _PLAN_SAFE_FRAMEWORK_TOOL_KINDS
                    or tool_compaction_keep_result_from_metadata(metadata)
                ):
                    keep_result_tools.add(tool_def.name)
                dedupe = tool_context_dedupe_from_metadata(metadata)
                if dedupe is not None:
                    context_dedupe_by_tool[tool_def.name] = dedupe
            compaction_policy.keep_result_tools = frozenset(keep_result_tools)
            compaction_policy.context_dedupe_by_tool = context_dedupe_by_tool
        if not plan_mode:
            return tool_defs
        return [
            tool_def
            for tool_def in tool_defs
            if tool_def.tool_kind in _PLAN_SAFE_FRAMEWORK_TOOL_KINDS
            or tool_plan_safe_from_metadata(tool_def.metadata)
        ]

    return prepare


def _assistant_text_output(value: str) -> AssistantTextOutput:
    return AssistantTextOutput(text=value)


def _event_stream_capability(
    sink: EventSink,
    recorder: AgentRunRecorder,
    agent_run_seq: int,
    tool_operations: ToolOperationBridge | None = None,
    *, output_preview: OutputPreview | None = None,
    streamed_output_bytes: int | None = None,
    delegation_tool_names: tuple[str, ...] = (),
) -> ProcessEventStream[AgentContext[object]]:
    remaining = streamed_output_bytes

    async def forward(
        _ctx: PydanticRunContext[AgentContext[object]],
        events: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterator[AgentStreamEvent]:
        nonlocal remaining
        preview = None if output_preview is None else output_preview.new_stream()
        preview_attempt: tuple[JsonValue, JsonValue] | None = None
        tool_started: dict[str, tuple[str, int]] = {}
        async for event in events:
            position: dict[str, JsonValue] = {"agent_run_seq": agent_run_seq, **recorder.stream_position}
            if isinstance(event, FunctionToolCallEvent):
                started = datetime.now(timezone.utc).isoformat(), monotonic_ns()
                tool_started[event.part.tool_call_id] = started
                position["started_at"] = started[0]
            elif isinstance(event, FunctionToolResultEvent):
                started = tool_started.pop(event.part.tool_call_id, None)
                tool_duration_ms = None if started is None else (monotonic_ns() - started[1]) // 1_000_000
                if started is not None:
                    position["started_at"] = started[0]
            emission = _map_event(event, delegation_tool_names=delegation_tool_names)
            if remaining is not None and isinstance(emission, LiveDelta):
                content = emission.content
                if len(content) > remaining or (remaining := remaining - len(content.encode("utf-8"))) < 0:
                    raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE, "Generated content exceeds the turn output budget")
            if isinstance(event, (PartStartEvent, PartDeltaEvent, PartEndEvent)):
                position["part_index"] = event.index
            timing = None
            if isinstance(event, (PartStartEvent, PartEndEvent)) and isinstance(event.part, ThinkingPart):
                timing = recorder.observe_thinking_part(
                    event.part, event.index, complete=isinstance(event, PartEndEvent),
                )
                if timing is not None:
                    position.update(timing)
            if preview is not None and "message_seq" not in position:
                request_seq = position.get("model_request_seq")
                if type(request_seq) is int:
                    direct_attempt_seq = recorder.direct_stream_attempt_seq(request_seq)
                    if direct_attempt_seq is not None:
                        position["stream_attempt_seq"] = direct_attempt_seq
                attempt = (request_seq, position.get("stream_attempt_seq"))
                if preview_attempt is not None and preview_attempt != attempt:
                    preview = preview.new_stream()
                preview_attempt = attempt
                update = preview.observe(event)
                if update is not None:
                    content, preview_position = update
                    await sink(LiveDelta(ExecutionDeltaType.ASSISTANT_OUTPUT_PREVIEW, content,
                                         {**{key: value for key, value in position.items() if key != "message_seq"},
                                          **preview_position}))
            if isinstance(event, PartStartEvent):
                recorder.stage_response_part(event.part, event.index, complete=False)
            elif isinstance(event, PartDeltaEvent):
                recorder.stage_response_delta(event.delta, event.index)
            elif isinstance(event, PartEndEvent):
                message_seq = recorder.stage_response_part(event.part, event.index)
                if "stream_attempt_seq" not in position:
                    position["message_seq"] = message_seq
                position["part_index"] = event.index
            elif isinstance(event, FunctionToolCallEvent):
                await recorder.record_tool_start(event.part, _ctx.run_step, source_messages=_ctx.messages)
            elif isinstance(event, FunctionToolResultEvent):
                duration_ms = await recorder.record_tool_result_boundary(
                    event.part, _ctx.run_step, duration_ms=tool_duration_ms, started_at=started[0] if started else None,
                )
                if duration_ms is not None:
                    position["duration_ms"] = duration_ms
            # Synthesized deltas for an already captured response have a
            # transcript message sequence, not a live preview coordinate.
            live_preview = isinstance(emission, LiveDelta) and "message_seq" not in position
            if live_preview or timing is not None:
                request_seq = position.get("model_request_seq")
                if type(request_seq) is int:
                    direct_attempt_seq = recorder.direct_stream_attempt_seq(request_seq)
                    if direct_attempt_seq is not None:
                        position["stream_attempt_seq"] = direct_attempt_seq
            if live_preview and "stream_attempt_seq" in position:
                position["part_start"] = isinstance(event, PartStartEvent)
                emission = LiveDelta(emission.event_type, emission.content, position)
            if isinstance(emission, DurableBoundary):
                if isinstance(event, (FunctionToolCallEvent, FunctionToolResultEvent)):
                    if (selector := mcp_model_tool_identity(
                        event.part.tool_name, recorder.mcp_selector_for_call(event.part),
                    )) is not None:
                        position["mcp_selector"] = selector
                    if (argument_preview := recorder.tool_argument_preview_for_call(event.part.tool_call_id)) is not None:
                        position["argument_preview"] = argument_preview
                    origin = recorder.tool_call_position(event.part.tool_call_id)
                    if origin is not None:
                        position["tool_position"] = list(origin)
                        position["tool_model_request_seq"] = recorder.model_request_seq_for_tool_call(event.part.tool_call_id)
                emission = replace(emission, payload={**emission.payload, **position})
            if emission is None:
                event_type = type(event)
                _logger.debug(
                    "pydantic event not projected: type=%s:%s",
                    event_type.__module__,
                    event_type.__qualname__,
                )
            else:
                await sink(emission)
                if (isinstance(event, FunctionToolResultEvent) and tool_operations is not None
                        and tool_operations.cancellation_requested):
                    _ctx.cancel()
            yield event

    return ProcessEventStream(forward, id="linktools.ai.event-stream")


def _thinking_capability(thinking: ThinkingValue) -> Thinking:
    return Thinking(effort=thinking, id="linktools.ai.thinking")


def _map_event(event: object, *, delegation_tool_names: tuple[str, ...] = ()) -> "AgentEmission | None":
    if (
        isinstance(event, PartStartEvent)
        and isinstance(event.part, TextPart)
    ):
        return LiveDelta(ExecutionDeltaType.ASSISTANT_TEXT_DELTA, event.part.content)
    if (
        isinstance(event, PartStartEvent)
        and isinstance(event.part, ThinkingPart)
    ):
        return LiveDelta(
            ExecutionDeltaType.ASSISTANT_THINKING_DELTA, event.part.content
        )
    if (
        isinstance(event, PartDeltaEvent)
        and isinstance(event.delta, TextPartDelta)
        and event.delta.content_delta
    ):
        return LiveDelta(
            ExecutionDeltaType.ASSISTANT_TEXT_DELTA, event.delta.content_delta
        )
    if (
        isinstance(event, PartDeltaEvent)
        and isinstance(event.delta, ThinkingPartDelta)
        and event.delta.content_delta
    ):
        return LiveDelta(
            ExecutionDeltaType.ASSISTANT_THINKING_DELTA, event.delta.content_delta
        )
    if isinstance(event, PartEndEvent) and isinstance(event.part, TextPart):
        text = event.part.content
        return DurableBoundary(
            ExecutionEventType.ASSISTANT_PART_COMPLETED,
            {
                "part_type": "text",
                "digest": canonical_sha256(text),
                "characters": len(text),
            },
        )
    if isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
        text = event.part.content
        return DurableBoundary(
            ExecutionEventType.ASSISTANT_PART_COMPLETED,
            {
                "part_type": "thinking",
                "digest": canonical_sha256(text),
                "characters": len(text),
            },
        )
    if isinstance(event, FunctionToolCallEvent):
        part = event.part
        try:
            arguments = part.args_as_dict()
        except (TypeError, ValueError):
            arguments = part.args
        payload = {
            "call_id": part.tool_call_id,
            "tool_name": part.tool_name,
            "arguments_digest": canonical_sha256(arguments),
        }
        return DurableBoundary(ExecutionEventType.TOOL_CALL_STARTED, payload)
    if isinstance(event, FunctionToolResultEvent):
        part = event.part
        if isinstance(part, ToolReturnPart) and part.outcome == "retried":
            return DurableBoundary(
                ExecutionEventType.TOOL_CALL_FINISHED,
                {
                    "call_id": part.tool_call_id,
                    "tool_name": part.tool_name or "unknown",
                    "result_digest": None,
                    "status": "FAILED",
                    "error_code": ErrorCode.TOOL_RETRY_REQUIRED.value,
                },
                live_error_message=tool_error_message(part),
            )
        if isinstance(part, ToolReturnPart):
            success = part.outcome == "success"
            delivery = tool_delivery_summary(part)
            delegate_result = delegate_result_summary(part, tool_names=delegation_tool_names)
            return DurableBoundary(
                ExecutionEventType.TOOL_CALL_FINISHED,
                {
                    "call_id": part.tool_call_id,
                    "tool_name": part.tool_name,
                    "result_digest": (
                        tool_return_content_digest(part.content) if success else None
                    ),
                    "status": "SUCCEEDED" if success else "FAILED",
                    **({"tool_delivery": delivery} if delivery is not None else {}),
                    **({"delegate_result": delegate_result} if delegate_result is not None else {}),
                    **({"error_code": ErrorCode.AUTHORIZATION_DENIED.value} if part.outcome == "denied" else {}),
                },
                live_error_message=tool_error_message(part),
            )
    return None


def _cleanup_cause(error: BaseException) -> "AIError | None":
    cause = error.__cause__
    if isinstance(cause, AIError) and (
        cause.code in {ErrorCode.SANDBOX_CLEANUP_FAILED, ErrorCode.MCP_CLEANUP_FAILED}
        or (
            cause.code is ErrorCode.STORAGE_UNAVAILABLE
            and cause.safe_details.get("phase") == "asset_materialization_cleanup"
        )
    ):
        return cause
    return None


def _with_cleanup_diagnostic(error: AIError, source: BaseException) -> AIError:
    cleanup = _cleanup_cause(source)
    if cleanup is None:
        return error
    details = dict(error.safe_details)
    details[_SECONDARY_ERROR_CODE_KEY] = cleanup.code.value
    return AIError(
        error.code,
        str(error),
        category=error.category,
        retryable=error.retryable,
        operation_id=error.operation_id,
        safe_details=details,
        diagnostics=error.diagnostics,
    )


def _failed_fallback_error(
    error: AIError, *, usage_limits: UsageLimits, run_usage: RunUsage,
) -> AIError:
    # The SDK commits an interrupted continuation only after the streaming
    # failure escapes. Its earlier attempt subtotal can miss this final limit.
    if "failed_attempts" not in error.safe_details:
        return error
    try:
        usage_limits.check_tokens(run_usage)
        usage_limits.check_cost(run_usage, warn_if_cost_unavailable=False)
    except UsageLimitExceeded:
        return AIError(
            ErrorCode.EXECUTION_USAGE_LIMIT_EXCEEDED, retryable=False,
            safe_details={
                **error.safe_details,
                "limits": _limit_details(usage_limits),
                "usage": _usage_details(run_usage),
            },
            diagnostics=error.diagnostics,
        )
    return error


def _execution_error(
    error: Exception,
    *,
    usage_limits: UsageLimits,
    run_usage: RunUsage,
) -> AIError:
    if isinstance(error, OutputTokenLimitExceeded):
        return AIError(
            ErrorCode.MODEL_RESPONSE_INVALID,
            retryable=False,
            safe_details={"phase": "model_response", "reason": MODEL_OUTPUT_LIMIT_REASON},
            diagnostics=ErrorDiagnostics.from_exception(error),
        )
    output_error = output_validation_error(
        error,
        code=(
            ErrorCode.MODEL_RESPONSE_INVALID
            if isinstance(error, UnexpectedModelBehavior)
            else ErrorCode.OUTPUT_VALIDATION_FAILED
        ),
    )
    provider_error = model_binding_error(error)
    if provider_error is not None:
        if output_error is not None:
            provider_error.diagnostics = output_error.diagnostics
        return provider_error
    if output_error is not None and isinstance(error, (UnexpectedModelBehavior, ValidationError)):
        return output_error
    diagnostics = (
        output_error.diagnostics
        if output_error is not None else ErrorDiagnostics.from_exception(error)
    )
    if isinstance(error, UsageLimitExceeded):
        return AIError(
            ErrorCode.EXECUTION_USAGE_LIMIT_EXCEEDED,
            retryable=False,
            safe_details={
                "limits": _limit_details(usage_limits),
                "usage": _usage_details(run_usage),
            },
            diagnostics=diagnostics,
        )
    if isinstance(error, RunCancelled):
        return AIError(
            ErrorCode.EXECUTION_CANCELLED,
            retryable=False,
            diagnostics=diagnostics,
        )
    if isinstance(error, ConcurrencyLimitExceeded):
        return AIError(
            ErrorCode.EXECUTION_CONCURRENCY_LIMIT_EXCEEDED,
            retryable=True,
            diagnostics=diagnostics,
        )
    if isinstance(error, ContentFilterError):
        return AIError(
            ErrorCode.MODEL_CONTENT_FILTERED,
            retryable=False,
            diagnostics=diagnostics,
        )
    if isinstance(error, UnexpectedModelBehavior):
        return AIError(
            ErrorCode.MODEL_RESPONSE_INVALID,
            retryable=False,
            safe_details={"phase": "model_response", "reason": "unexpected_model_behavior"},
            diagnostics=diagnostics,
        )
    if isinstance(error, ValidationError):
        return AIError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            retryable=False,
            safe_details={"phase": "output_validation", "reason": "validation_error"},
            diagnostics=diagnostics,
        )
    if isinstance(error, UserError):
        return AIError(
            ErrorCode.INTERNAL_ERROR,
            retryable=False,
            safe_details={"phase": "agent_execution"},
            diagnostics=diagnostics,
        )
    return AIError(
        ErrorCode.INTERNAL_ERROR,
        retryable=False,
        safe_details={"phase": "agent_execution"},
        diagnostics=diagnostics,
    )


def _usage_metrics(value: RunUsage) -> UsageMetrics:
    return UsageMetrics(
        model_requests=value.requests,
        tool_calls=value.tool_calls,
        input_tokens=value.input_tokens,
        output_tokens=value.output_tokens,
        cache_read_tokens=value.cache_read_tokens,
        cache_write_tokens=value.cache_write_tokens,
    )


def _limit_details(value: UsageLimits) -> dict[str, int | None]:
    return {
        "model_requests": value.request_limit,
        "tool_calls": value.tool_calls_limit,
        "input_tokens": value.input_tokens_limit,
        "output_tokens": value.output_tokens_limit,
        "total_tokens": value.total_tokens_limit,
    }


def _usage_details(value: RunUsage) -> dict[str, int]:
    metrics = _usage_metrics(value)
    return {
        "model_requests": metrics.model_requests,
        "tool_calls": metrics.tool_calls,
        "input_tokens": metrics.input_tokens,
        "output_tokens": metrics.output_tokens,
        "total_tokens": metrics.total_tokens,
    }


__all__ = [
    "AgentEmission",
    "AgentExecutionOutcome",
    "AgentExecutionResult",
    "AgentExecutor",
    "DurableBoundary",
    "EventSink",
    "LiveDelta",
    "UsageSink",
]
