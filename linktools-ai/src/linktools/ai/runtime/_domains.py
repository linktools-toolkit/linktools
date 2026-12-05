#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plural Runtime domain entry points."""

import asyncio
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Generic, Literal, TypeVar, cast, overload
from linktools.types import MISSING, MissingType

from ..session import SessionTurnNotice, SessionAdmission, SessionTurnAdmission, PublishedSessionTurn, SessionService, SessionContext, normalize_session_context
from ..agent import AgentBindingContract
from ..core import (
    AuthorizationAction, BudgetUsage, CorrelationData, JsonValue, Principal, PromptLimits, ResourceKind, ResourceRef, normalize_correlation, normalize_json_value, overlay_correlation,
    validate_agent_id, validate_execution_id, validate_session_id, validate_session_request_key,
)
from ..errors import AIError, ErrorCode
from ..persistence.turns import SessionTurnKey
from ..observe import WaitResult, RuntimeMetricsControl
from ..observe.stream import validate_timeout
from ..model import normalize_input_files
from ..inputs import CanonicalUserInput, CaptureInputRequest, ExecutionInputCaptureRef, InputCaptures
from ..execution import ExecutionRecoveryEffect, ResolveToolEffectRequest, ToolEffectResolutionResult
from ..execution import ApprovalDecisionRequest, ApprovalDecisionResult, ApprovalView, ArtifactDownload, ArtifactView, CancelExecutionRequest, CancelExecutionResult, ExecutionEvent, ExecutionHistoryItem, ExecutionResult, ExecutionTraceItem, ExecutionTreeEvent, ExecutionObservationEvent, ExecutionView, ExternalCallView, ExternalResolution, ExternalSupplyRequest, ExternalSupplyResult, ForkExecutionRequest, ListExecutionRequest, ModelInteractionItem, Page, RetryExecutionRequest, UsageReadCutoff, ExecutionService
from ._turn_notices import TurnNotice, TurnNoticeScope, TurnNoticeTransport
from ..session import CloseSessionRequest, CreateSessionRequest, ForkSessionRequest, ListSessionRequest, SessionDetail, SessionHistoryItem, SessionTurn, SessionView, UpdateSessionRequest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from ..core import AuthorizationPolicy, ExecutionMode, RunBudget
    from ..persistence.turns import SqlSessionTurns
    from ._agent_binding_resolver import _AgentBindingResolver
    from ..model import UserPromptInput
    from pydantic import BaseModel
    from ._agent import Agent, Session
    from ..execution import Execution
    from ..observe import MetricRecorderStatus, MetricFlushResult
    from ._runtime_service import Runtime
    from ._regenerable_turn import _RegenerableTurnRunner, _SessionTurnStartReceipt
    from ._agent_executor import AgentEmission
    from ._native_session import _NativeSession, _NativeSessionTurn, _NativeTurnRead, _NativeTurnResult
    from .turn_clients import _SessionOccupancy

AppT = TypeVar("AppT")


def _request_correlation(value: "Mapping[str, object] | None") -> CorrelationData:
    try:
        return normalize_correlation(value)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error


def _snapshot_session_metadata(metadata: "Mapping[str, JsonValue] | None") -> dict[str, JsonValue]:
    if metadata is None:
        return {}
    try:
        # The outer Mapping is an API input; the JSON normalizer detaches its
        # nested containers before any authorization or workspace await.
        values = cast(dict[str, JsonValue], normalize_json_value(dict(metadata)))
    except (TypeError, ValueError, RecursionError) as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": "metadata"}) from error
    if any(key.startswith("linktools.ai.") for key in values):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    return values


class RuntimeAgents(Generic[AppT]):
    def __init__(self, get_agent: Callable[[str], "Agent[AppT]"], restore_agent: Callable[[AgentBindingContract], "Agent[AppT]"]) -> None:
        self._get_agent = get_agent
        self._restore_agent = restore_agent

    def get(self, agent_id: str = "default") -> "Agent[AppT]":
        return self._get_agent(agent_id)

    def restore(self, binding: AgentBindingContract) -> "Agent[AppT]":
        """Keep recorded behavior; resolve current resources when observed or started."""
        return self._restore_agent(binding)


class RuntimeExecutions(Generic[AppT]):
    def __init__(
        self,
        service: ExecutionService,
        get_execution: Callable[[str, Principal | None], Awaitable["Execution[AppT]"]],
        input_captures: InputCaptures | None = None,
        *,
        bind_execution: Callable[[str, Principal], "Execution[AppT]"],
        ensure_open: Callable[[], None] = lambda: None,
    ) -> None:
        self._service = service
        self._get_execution = get_execution
        self._bind_execution = bind_execution
        self._input_captures = input_captures
        self._ensure_open = ensure_open

    async def _retry_execution(
        self,
        execution_id: str,
        user_prompt: CanonicalUserInput,
        *,
        files: "Sequence[str]",
        principal: Principal,
        idempotency_key: "str | None",
        correlation: "Mapping[str, object] | None" = None,
    ) -> "Execution[AppT]":
        self._ensure_open()
        request = RetryExecutionRequest(
            user_prompt=user_prompt,
            principal=principal,
            idempotency_key=secrets.token_urlsafe(32) if idempotency_key is None else idempotency_key,
            correlation=_request_correlation(correlation),
            files=normalize_input_files(files),
        )
        return await self.retry(execution_id, request)

    async def _fork_execution(
        self,
        execution_id: str,
        user_prompt: CanonicalUserInput,
        *,
        files: "Sequence[str]",
        budget: "RunBudget | None" = None,
        principal: Principal,
        idempotency_key: "str | None",
        correlation: "Mapping[str, object] | None" = None,
    ) -> "Execution[AppT]":
        self._ensure_open()
        request = ForkExecutionRequest(
            user_prompt=user_prompt,
            principal=principal,
            idempotency_key=secrets.token_urlsafe(32) if idempotency_key is None else idempotency_key,
            correlation=_request_correlation(correlation),
            files=normalize_input_files(files),
            budget=budget,
        )
        return await self.fork(execution_id, request)

    async def get(
        self,
        execution_id: str,
        *,
        principal: Principal | None = None,
    ) -> "Execution[AppT]":
        return await self._get_execution(execution_id, principal)

    async def capture_input(self, execution_id: str, request: CaptureInputRequest) -> ExecutionInputCaptureRef:
        self._ensure_open()
        if self._input_captures is None:
            from ..errors import AIError, ErrorCode
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        return await self._input_captures.capture_input(execution_id, request)

    async def budget_usage(self, execution_id: str, *, principal: Principal) -> BudgetUsage | None:
        self._ensure_open()
        return await self._service.budget_usage(execution_id, principal=principal)

    async def inspect(self, execution_id: str, *, principal: Principal) -> ExecutionView:
        return await self._service.inspect(execution_id, principal=principal)

    async def list(self, request: ListExecutionRequest) -> Page[ExecutionView]:
        return await self._service.list(request)

    async def list_children(self, execution_id: str, *, principal: Principal) -> tuple[ExecutionView, ...]:
        return await self._service.list_children(execution_id, principal=principal)

    async def result(self, execution_id: str, *, principal: Principal) -> ExecutionResult:
        return await self._service.result(execution_id, principal=principal)

    @overload
    async def wait(
        self, execution_id: str, *, principal: Principal,
        on_event: Callable[[ExecutionTreeEvent], Awaitable[None]] | None = None,
        cursor: str | None = None, include_event_content: bool = False,
        timeout_seconds: float | None = None, close_timeout_seconds: float | MissingType = MISSING,
        raise_on_stream_error: bool = False,
        include_model_interactions: Literal[False] = False,
    ) -> WaitResult[ExecutionResult]: ...

    @overload
    async def wait(
        self, execution_id: str, *, principal: Principal,
        on_event: Callable[[ExecutionObservationEvent], Awaitable[None]] | None = None,
        cursor: str | None = None, include_event_content: bool = False,
        timeout_seconds: float | None = None, close_timeout_seconds: float | MissingType = MISSING,
        raise_on_stream_error: bool = False,
        include_model_interactions: Literal[True],
    ) -> WaitResult[ExecutionResult]: ...

    @overload
    async def wait(
        self, execution_id: str, *, principal: Principal,
        on_event: Callable[[ExecutionTreeEvent | ExecutionObservationEvent], Awaitable[None]] | None = None,
        cursor: str | None = None, include_event_content: bool = False,
        timeout_seconds: float | None = None, close_timeout_seconds: float | MissingType = MISSING,
        raise_on_stream_error: bool = False,
        include_model_interactions: bool,
    ) -> WaitResult[ExecutionResult]: ...

    async def wait(
        self, execution_id: str, *, principal: Principal,
        on_event: Callable[[ExecutionTreeEvent], Awaitable[None]] | Callable[[ExecutionObservationEvent], Awaitable[None]] | None = None,
        cursor: str | None = None, include_event_content: bool = False,
        timeout_seconds: float | None = None, close_timeout_seconds: float | MissingType = MISSING,
        raise_on_stream_error: bool = False,
        include_model_interactions: bool = False,
    ) -> WaitResult[ExecutionResult]:
        execution = await self.get(execution_id, principal=principal)
        return await execution.wait(
            on_event=on_event, cursor=cursor, include_event_content=include_event_content,
            timeout_seconds=timeout_seconds, close_timeout_seconds=close_timeout_seconds,
            raise_on_stream_error=raise_on_stream_error,
            include_model_interactions=include_model_interactions,
        )

    async def retry(self, execution_id: str, request: RetryExecutionRequest) -> "Execution[AppT]":
        self._ensure_open()
        handle = await self._service.retry(execution_id, request)
        return self._bind_execution(handle.execution_id, request.principal)

    async def fork(self, execution_id: str, request: ForkExecutionRequest) -> "Execution[AppT]":
        self._ensure_open()
        handle = await self._service.fork(execution_id, request)
        return self._bind_execution(handle.execution_id, request.principal)

    async def cancel(self, execution_id: str, request: CancelExecutionRequest) -> CancelExecutionResult:
        self._ensure_open()
        return await self._service.cancel(execution_id, request)

    async def recovery_effects(self, execution_id: str, *, principal: Principal) -> tuple[ExecutionRecoveryEffect, ...]:
        return await self._service.recovery_effects(execution_id, principal=principal)

    async def resolve_tool_effect(self, execution_id: str, request: ResolveToolEffectRequest) -> ToolEffectResolutionResult:
        self._ensure_open()
        return await self._service.resolve_tool_effect(execution_id, request)

    async def recover(
        self,
        execution_id: str,
        *,
        principal: Principal,
        idempotency_key: str | None = None,
    ) -> "Execution[AppT]":
        """Take over recoverable work after its previous executor stopped.

        Reusing a key observes the same recovery attempt. Without a key each
        invocation can supersede an earlier attempt. A deferred execution resumes
        only when its persisted approvals and external results are complete. An
        incomplete frontier stays waiting without consuming the key, so the same
        key can be retried after its results arrive.
        """
        self._ensure_open()
        handle = await self._service.recover(
            execution_id, principal=principal, idempotency_key=idempotency_key,
        )
        return self._bind_execution(handle.execution_id, principal)

    async def trace(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: str | None = None,
        limit: int = 100,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        tool_call_id: str | None = None,
    ) -> Page[ExecutionTraceItem]:
        return await self._service.trace(
            execution_id,
            principal=principal,
            cursor=cursor,
            limit=limit,
            agent_run_seq=agent_run_seq,
            model_request_seq=model_request_seq,
            step_index=step_index,
            tool_call_id=tool_call_id,
        )

    async def history(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: str | None = None,
        include_content: bool = False,
        limit: int = 100,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        tool_call_id: str | None = None,
        message_seq: int | None = None,
        part_index: int | None = None,
    ) -> Page[ExecutionHistoryItem]:
        return await self._service.history(
            execution_id,
            principal=principal,
            cursor=cursor,
            include_content=include_content,
            limit=limit,
            agent_run_seq=agent_run_seq,
            model_request_seq=model_request_seq,
            step_index=step_index,
            tool_call_id=tool_call_id,
            message_seq=message_seq,
            part_index=part_index,
        )

    async def model_interactions(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: str | None = None,
        include_content: bool = False,
        include_client_requests: bool = False,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        limit: int = 100,
        cutoffs: tuple[UsageReadCutoff, ...] | None = None,
    ) -> Page[ModelInteractionItem]:
        return await self._service.model_interactions(
            execution_id,
            principal=principal,
            cursor=cursor,
            include_content=include_content,
            **({"include_client_requests": include_client_requests} if include_client_requests is not False else {}),
            **({"agent_run_seq": agent_run_seq} if agent_run_seq is not None else {}),
            **({"model_request_seq": model_request_seq} if model_request_seq is not None else {}),
            limit=limit,
            cutoffs=cutoffs,
        )

async def _discard_turn_emission(_event: "AgentEmission") -> None:
    pass


class RuntimeSessions(Generic[AppT]):
    def __init__(
        self,
        service: SessionService | None,
        get_session: Callable[[str, Principal | None], Awaitable["Session[AppT]"]],
        *,
        bind_session: Callable[[SessionView, Principal], "Session[AppT]"],
        ensure_open: Callable[[], None] = lambda: None,
        turn_runner: "_RegenerableTurnRunner | None" = None,
        runtime: "Runtime[AppT] | None" = None,
        native_turn_read: "_NativeTurnRead | None" = None,
        turn_store: "SqlSessionTurns | None" = None,
        authorization: "AuthorizationPolicy | None" = None,
        binding_resolver: "_AgentBindingResolver | None" = None,
        require_session_available: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._service = service
        self._get_session = get_session
        self._bind_session = bind_session
        self._ensure_open = ensure_open
        self._turn_runner = turn_runner
        self._runtime = runtime
        self._native_turn_read = native_turn_read
        self._turn_store = turn_store
        self._authorization = authorization
        self._binding_resolver = binding_resolver
        self._require_session_available = require_session_available
        # Storage topology is fixed for this facade, even after the Runtime closes.
        # Authorization and Step admission do not select a different session store.
        self._uses_turn_sessions = turn_store is not None

    @property
    def supports_turn_sessions(self) -> bool:
        """Whether this host composed an authorized native turn runner."""
        return self._turn_runner is not None and self._runtime is not None

    @property
    def turn_attachment_limits(self) -> PromptLimits | None:
        """Effective binary limits for clients submitting canonical turns."""
        return None if self._turn_runner is None else self._turn_runner.attachment_limits

    @property
    def turn_phase_logging(self) -> bool:
        """Whether this Runtime opted in to canonical turn phase logs."""
        return self._turn_runner is not None and self._turn_runner.phase_logging

    def _require_turn_sessions(self) -> "tuple[_RegenerableTurnRunner, Runtime[AppT]]":
        self._ensure_open()
        runner, runtime = self._turn_runner, self._runtime
        if runner is None or runtime is None or self._authorization is None or self._require_session_available is None:
            raise AIError(
                ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                safe_details={"reason": "turn_session_authorization_not_configured"
                              if self._uses_turn_sessions else "turn_session_storage_not_configured"},
            )
        return runner, runtime

    def _bind_native_session(
        self, session_id: str, *, principal: Principal, local_workspace: bool,
    ) -> "_NativeSession[AppT, _NativeTurnResult]":
        from ._native_session import _NativeSession

        _, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        read = self._native_turn_read
        if read is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

        async def read_result(key: SessionTurnKey, actor: Principal) -> "_NativeTurnResult":
            return await read(key, actor, local_workspace)

        return _NativeSession(session_id, principal, runtime, self, read_result, local_workspace)

    async def create_turn_session(
        self, session_id: str, *, principal: Principal,
        metadata: "Mapping[str, JsonValue] | None" = None, idempotency_key: str | None = None,
        cwd: str | None = None,
    ) -> dict[str, JsonValue]:
        runner, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        if idempotency_key is not None:
            validate_session_request_key(idempotency_key)
        metadata = _snapshot_session_metadata(metadata)
        await self._require_session_available()
        return await runner.create_session(
            session_id, principal=principal, tenant_id=runtime.tenant_id,
            authorization=self._authorization,
            metadata=metadata, request_key=idempotency_key, cwd=cwd,
        )

    async def fork_turn_session(
        self, source_id: str, target_id: str, *, principal: Principal,
        expected_revision: int, idempotency_key: str,
    ) -> bool:
        """Create a session referencing the source's authorized committed prefix."""
        runner, runtime = self._require_turn_sessions()
        validate_session_id(source_id)
        validate_session_id(target_id)
        validate_session_request_key(idempotency_key)
        if source_id == target_id or type(expected_revision) is not int or expected_revision < 0:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        await self._require_session_available()
        return await runner.fork_session(
            source_id, target_id, principal=principal, tenant_id=runtime.tenant_id,
            authorization=self._authorization, expected_revision=expected_revision, request_id=idempotency_key,
        )

    async def update_turn_session(
        self, session_id: str, *, principal: Principal, expected_revision: int,
        metadata: "Mapping[str, JsonValue]", cwd: str | None = None, replace_cwd: bool = False,
    ) -> bool:
        return await self._mutate_turn_session(
            session_id, principal=principal, expected_revision=expected_revision,
            action=AuthorizationAction.SESSION_UPDATE, metadata=_snapshot_session_metadata(metadata),
            cwd=cwd, replace_cwd=replace_cwd,
        )

    async def close_turn_session(
        self, session_id: str, *, principal: Principal, expected_revision: int,
    ) -> bool:
        return await self._mutate_turn_session(
            session_id, principal=principal, expected_revision=expected_revision,
            action=AuthorizationAction.SESSION_CLOSE,
        )

    async def _mutate_turn_session(
        self, session_id: str, *, principal: Principal, expected_revision: int,
        action: AuthorizationAction, metadata: dict[str, JsonValue] | None = None,
        cwd: str | None = None, replace_cwd: bool = False,
    ) -> bool:
        runner, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        if type(expected_revision) is not int or expected_revision < 0:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if principal.tenant_id != runtime.tenant_id:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._require_session_available()
        store = self._turn_store
        if store is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        row = await store.get_session(session_id)
        if row is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._authorization.authorize(
            principal, action, ResourceRef(ResourceKind.SESSION, session_id, runtime.tenant_id),
        )
        # The write must use the snapshot read before policy evaluation.
        if row["revision"] != expected_revision:
            return False
        if action is AuthorizationAction.SESSION_CLOSE:
            return await store.close_session(
                session_id, expected_revision=expected_revision,
            )
        config = {**row["config_json"], "metadata": metadata}
        if replace_cwd:
            config["cwd"] = await runner.canonicalize_cwd(cwd)
        return await store.update_session(
            session_id, expected_revision=expected_revision, config=config, metadata_only=not replace_cwd,
        )

    async def start_turn(
        self, session_id: str, prompt: "UserPromptInput", *, agent: "str | Agent[AppT]", principal: Principal,
        idempotency_key: str, thinking: JsonValue = None, files: "Sequence[str]" = (),
        session_context: SessionContext = "all",
        mode: "ExecutionMode" = "run",
        planning: bool | None = None,
        budget: "RunBudget | None" = None,
        output: "type[BaseModel] | None" = None,
        correlation: "Mapping[str, object] | None" = None,
        attachment_display_names: tuple[str, ...] = (),
    ) -> "_NativeSessionTurn[AppT, _NativeTurnResult]":
        """Admit a turn; plan mode selects plan-safe execution, not a dry run.

        Optional attachment display names are public conversation labels in
        attachment order; they are not provider identifiers.
        """
        session = self._bind_native_session(session_id, principal=principal, local_workspace=False)
        receipt = await self._start_turn_receipt(
            session_id, prompt, agent=agent, principal=principal, idempotency_key=idempotency_key,
            thinking=thinking, files=files, session_context=session_context, mode=mode, planning=planning,
            budget=budget, output=output, correlation=correlation,
            attachment_display_names=attachment_display_names,
        )
        return replace(session._turn(receipt.turn_id, principal), _replayed=receipt.replayed)

    async def _start_turn_receipt(
        self, session_id: str, prompt: "UserPromptInput", *, agent: "str | Agent[AppT]", principal: Principal,
        idempotency_key: str, thinking: JsonValue = None, files: "Sequence[str]" = (),
        session_context: SessionContext = "all",
        mode: "ExecutionMode" = "run",
        planning: bool | None = None,
        budget: "RunBudget | None" = None,
        output: "type[BaseModel] | None" = None,
        correlation: "Mapping[str, object] | None" = None,
        attachment_display_names: tuple[str, ...] = (),
    ) -> "_SessionTurnStartReceipt":
        from ..model import validate_user_input
        from ._agent import Agent

        runner, runtime = self._require_turn_sessions()
        selected_binding = None
        if isinstance(agent, Agent):
            if agent.runtime is not runtime:
                raise AIError(ErrorCode.RUNTIME_SERVICE_MISMATCH)
            agent_id = agent.id

            async def resolve_selected_binding():
                port = agent.execution_port
                return await port._resolve_start_binding(output, captured=port.captured)
            selected_binding = resolve_selected_binding
        elif isinstance(agent, str):
            agent_id = agent
        else:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": "agent"})
        resolver = self._binding_resolver
        if resolver is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        validate_session_id(session_id)
        validate_agent_id(agent_id)
        validate_session_request_key(idempotency_key)
        if isinstance(prompt, str) and not prompt.strip():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, "A nonempty prompt is required")
        prompt = validate_user_input(prompt)
        await self._require_session_available()
        return await runner.start_session(
            session_id, agent_id=agent_id, prompt=prompt, principal=principal, namespace=runtime.namespace,
            tenant_id=runtime.tenant_id, app=runtime.app, authorization=self._authorization,
            resolver=resolver, request_key=idempotency_key, limits=runner.attachment_limits,
            event_sink=_discard_turn_emission, thinking=thinking, files=files, output=output,
            session_context=normalize_session_context(session_context), selected_binding=selected_binding,
            mode=mode, planning=planning, budget=budget,
            correlation=overlay_correlation(runtime.correlation, correlation),
            attachment_display_names=attachment_display_names,
        )

    async def budget_usage(self, session_id: str, turn_id: str, *, principal: Principal) -> BudgetUsage | None:
        """Read the admitted budget and current accounting for one native turn."""
        runner, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        validate_execution_id(turn_id)
        return await runner.read_budget_usage(
            SessionTurnKey(session_id, turn_id), principal=principal,
            tenant_id=runtime.tenant_id, authorization=self._authorization,
        )

    async def cancel_turn(self, session_id: str, turn_id: str, *, principal: Principal) -> bool:
        runner, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        validate_execution_id(turn_id)
        return await runner.cancel_session_turn(
            SessionTurnKey(session_id, turn_id), principal=principal,
            tenant_id=runtime.tenant_id, authorization=self._authorization,
        )

    async def recover_turn(
        self, session_id: str, turn_id: str, *, principal: Principal,
        mode: Literal["end", "resume"] = "end", expected_generation: int | None = None,
    ) -> bool:
        """End an expired ordinary turn without replay unless continuation is explicit."""
        runner, runtime = self._require_turn_sessions()
        validate_session_id(session_id)
        validate_execution_id(turn_id)
        if mode not in ("end", "resume"):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": "mode"})
        if expected_generation is not None and (
            mode != "end" or type(expected_generation) is not int or expected_generation < 1
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": "expected_generation"})
        if mode == "end":
            return await runner.abandon_session_turn(
                SessionTurnKey(session_id, turn_id), expected_generation=expected_generation, principal=principal,
                tenant_id=runtime.tenant_id, authorization=self._authorization,
            )
        resolver = self._binding_resolver
        if resolver is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        return await runner.recover_session_turn(
            SessionTurnKey(session_id, turn_id), principal=principal, namespace=runtime.namespace,
            tenant_id=runtime.tenant_id, app=runtime.app, authorization=self._authorization,
            resolver=resolver, limits=runner.attachment_limits, event_sink=_discard_turn_emission,
        )

    def observe_turn_session(
        self, session_id: str, callback: Callable[[dict[str, JsonValue]], None], *, local_tool_feedback: bool = False,
    ) -> Callable[[], None]:
        """Register a trusted host callback. Authorize before forwarding any frame."""
        runner, _ = self._require_turn_sessions()
        validate_session_id(session_id)
        return runner.observe(session_id, callback, local_tool_feedback=local_tool_feedback)

    def observe_turn_lifecycle(
        self, callback: Callable[[dict[str, JsonValue]], None],
    ) -> Callable[[], None]:
        """Register a trusted host carrier for body-free committed notifications."""
        runner, _ = self._require_turn_sessions()
        return runner.observe_lifecycle(callback)

    def invalidate_turn_session(
        self, session_id: str, turn_id: str, *, revision: int, phase: str = "admitted",
    ) -> None:
        """Notify any local observers to re-read the authoritative session."""
        runner, _ = self._require_turn_sessions()
        validate_session_id(session_id)
        validate_execution_id(turn_id)
        if type(revision) is not int or revision < 1 or phase not in ("admitted", "terminal", "cancelling", "waiting"):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        runner.invalidate_session(session_id, turn_id, revision=revision, phase=phase)

    @asynccontextmanager
    async def bridge_turn_notices(self, transport: TurnNoticeTransport) -> AsyncIterator[None]:
        """Attach a trusted host's advisory channel for the lifetime of this Runtime."""
        runner, runtime = self._require_turn_sessions()
        scope = TurnNoticeScope(runtime.namespace, runtime.tenant_id)

        def receive(notice: TurnNotice) -> None:
            if notice.scope == scope:
                runner.invalidate_session(notice.session_id, notice.turn_id, revision=notice.revision, phase=notice.phase)

        def gap(affected: TurnNoticeScope) -> None:
            if affected == scope:
                runner.invalidate_observed_sessions()

        def publish(frame: dict[str, JsonValue]) -> None:
            transport.offer(TurnNotice(
                scope, frame["session_id"], frame["turn_id"], frame["revision"], frame["phase"],
            ))

        async with transport.subscribe(scope, on_notice=receive, on_gap=gap):
            detach = runner.observe_lifecycle(publish)
            try:
                yield
            finally:
                detach()

    def _agent_session_service(self) -> SessionService:
        service = self._service
        if service is None:
            self._require_turn_sessions()
            raise AIError(ErrorCode.CAPABILITY_POLICY_CONFLICT, "Use the native session API on this host")
        return service

    async def _inspect_native_session(
        self, session_id: str, principal: Principal | None,
    ) -> "tuple[Principal, dict[str, JsonValue]]":
        _, runtime = self._require_turn_sessions()
        await self._require_session_available()
        history = runtime.history
        if history is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        actor = runtime.default_principal if principal is None else principal
        return actor, await history.turn_session_state(session_id, principal=actor)

    async def get(
        self, session_id: str, *, principal: Principal | None = None,
    ) -> "Session[AppT] | _NativeSession[AppT, _NativeTurnResult]":
        if self._uses_turn_sessions:
            actor, _ = await self._inspect_native_session(session_id, principal)
            return self._bind_native_session(session_id, principal=actor, local_workspace=False)
        return await self._get_session(session_id, principal)

    async def inspect(
        self, session_id: str, *, principal: Principal,
    ) -> "SessionView | dict[str, JsonValue]":
        """Read the owning session's current state without constructing a handle."""
        self._ensure_open()
        if self._uses_turn_sessions:
            _, state = await self._inspect_native_session(session_id, principal)
            return state
        return await self._inspect_agent_session(session_id, principal=principal)

    async def _inspect_agent_session(self, session_id: str, *, principal: Principal) -> SessionView:
        self._ensure_open()
        return await self._agent_session_service().get(session_id, principal=principal)

    @contextmanager
    def capture_published_turn(
        self, session_id: str, execution_id: str, *, principal: Principal,
    ) -> Iterator[Callable[[], Awaitable[PublishedSessionTurn | None]]]:
        """Enroll before draining the local execution stream, then read after wait.

        None means no complete publication was captured. Fetch the exact
        committed turn through History when needed. This is not current state.
        """
        self._ensure_open()
        with self._agent_session_service().capture_published_turn(session_id, execution_id, principal=principal) as captured:
            async def read() -> PublishedSessionTurn | None:
                self._ensure_open()
                return await captured()
            yield read

    def observe_changes(self, session_id: str, on_invalidate: Callable[[], None]) -> Callable[[], None]:
        """Subscribe a trusted host to this Runtime's local session invalidations.

        No initial event, snapshot, authorization grant, external notification
        or expiry timer is provided. Read current state through the authorized
        API when needed. The synchronous callback must schedule rather than
        perform I/O. Unsubscribe when done; Runtime close removes subscriptions.
        """
        self._ensure_open()
        return self._agent_session_service().observe_changes(session_id, on_invalidate)

    def observe_turns(
        self, handler: Callable[[SessionTurnNotice], None],
    ) -> Callable[[], None]:
        """Subscribe a trusted host to agent-bound execution turn milestones.

        Native session hosts use :meth:`observe_turn_lifecycle` instead.

        Best-effort notices carry confirmed admission and release or display-only
        tool progress. They omit prompts, raw tool payloads, and model output.
        The synchronous callback must only schedule work, not do I/O; the host
        owns transport. No replay, remote subscription, or authorization is
        provided. Read current state through the authorized API as needed.
        """
        self._ensure_open()
        return self._agent_session_service().observe_turns(handler)

    def invalidate(self, session_id: str) -> None:
        """Wake existing local watches to reread current authorized session state."""
        self._ensure_open()
        self._agent_session_service().invalidate(session_id)

    def watch(
        self, session_id: str, *, principal: Principal,
    ) -> "AsyncIterator[SessionView] | AsyncIterator[_SessionOccupancy]":
        """Observe the configured session owner's local occupancy changes."""
        self._ensure_open()
        if self._uses_turn_sessions:
            return self._bind_native_session(session_id, principal=principal, local_workspace=False).watch()
        return self._agent_session_service().watch(session_id, principal=principal)

    async def lookup_admission(
        self, session_id: str, *, principal: Principal, idempotency_key: str,
    ) -> SessionAdmission | SessionTurnAdmission | None:
        """Read an accepted request without starting or reconciling execution.

        None means no retained admission. An uncertain admission raises
        EXECUTION_START_UNKNOWN; retry with the same key, never a fresh key.
        Callers must still compare their original request with the frozen input.
        """
        self._ensure_open()
        if self._uses_turn_sessions:
            runner, runtime = self._require_turn_sessions()
            validate_session_request_key(idempotency_key)
            await self._inspect_native_session(session_id, principal)
            return await runner.lookup_admission(
                session_id, idempotency_key, principal=principal, authorization=self._authorization,
            )
        return await self._agent_session_service().lookup_admission(
            session_id, principal=principal, idempotency_key=idempotency_key,
        )

    @overload
    async def create(self, agent_id: str, request: CreateSessionRequest) -> "Session[AppT]": ...

    @overload
    async def create(self, agent_id: CreateSessionRequest) -> "_NativeSession[AppT, _NativeTurnResult]": ...

    async def create(
        self, agent_id: str | CreateSessionRequest, request: CreateSessionRequest | None = None,
    ) -> "Session[AppT] | _NativeSession[AppT, _NativeTurnResult]":
        if isinstance(agent_id, CreateSessionRequest):
            if request is not None:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID, "SQL sessions require only a create request")
            request = agent_id
            session = self._bind_native_session(
                request.session_id, principal=request.principal, local_workspace=False,
            )
            await self.create_turn_session(
                request.session_id, principal=request.principal, cwd=request.cwd, metadata=request.metadata,
                idempotency_key=request.idempotency_key,
            )
            return session
        if not isinstance(agent_id, str) or request is None:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, "This session backend requires an Agent")
        view = await self.create_view(agent_id, request)
        return self._bind_session(view, request.principal)

    async def create_view(self, agent_id: str, request: CreateSessionRequest) -> SessionView:
        """Return the authorized creation result without a separate session read."""
        self._ensure_open()
        return await self._agent_session_service().create(agent_id, request)

    async def reconcile(self, session_id: str, *, principal: Principal) -> SessionView:
        self._ensure_open()
        return await self._agent_session_service().reconcile(session_id, principal=principal)

    async def wait_inactive(
        self, session_id: str, *, principal: Principal, timeout_seconds: float | None = None,
        observation_timeout_seconds: float | None = None,
    ) -> "SessionView | dict[str, JsonValue]":
        """Wait for a non-consuming, point-in-time inactive session observation."""
        self._ensure_open()
        if not self._uses_turn_sessions:
            return await self._agent_session_service().wait_inactive(
                session_id, principal=principal, timeout_seconds=timeout_seconds,
                observation_timeout_seconds=observation_timeout_seconds,
            )
        validate_timeout(timeout_seconds)
        validate_timeout(observation_timeout_seconds)
        runner, _ = self._require_turn_sessions()
        wake = asyncio.Event()
        delay = 1.0

        def changed(frame: dict[str, JsonValue]) -> None:
            if frame.get("type") == "terminal" or (
                frame.get("type") == "gap"
                and frame.get("phase") not in ("waiting", "cancelling")
            ):
                wake.set()

        deadline = asyncio.timeout(timeout_seconds)
        unsubscribe = self.observe_turn_session(session_id, changed)
        try:
            async with deadline:
                while True:
                    wake.clear()
                    observation = asyncio.timeout(observation_timeout_seconds)
                    try:
                        async with observation:
                            _, view = await self._inspect_native_session(session_id, principal)
                    except TimeoutError as error:
                        if not observation.expired():
                            raise
                        raise TimeoutError("session inactivity observation timed out") from error
                    if deadline.expired() or observation.expired():
                        raise TimeoutError("session inactivity observation timed out")
                    active = view["active_turn_id"]
                    if active is None:
                        return view
                    if not isinstance(active, str):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "session_wait", "reason": "active_turn_id_not_text"},
                        )
                    if runner.has_local_producer(SessionTurnKey(session_id, active)):
                        await wake.wait()
                        delay = 1.0
                        continue
                    # A peer may publish without a notice carrier. Recheck only
                    # this SDK wait, with backoff; local producers wake directly.
                    passive = asyncio.timeout(delay)
                    try:
                        async with passive:
                            await wake.wait()
                    except TimeoutError:
                        if not passive.expired():
                            raise
                        delay = min(30.0, delay * 2)
                    else:
                        delay = 1.0
        except TimeoutError as error:
            if not deadline.expired():
                raise
            raise AIError(ErrorCode.WAIT_TIMEOUT, safe_details={"scope": "session", "resource_id": session_id}) from error
        finally:
            unsubscribe()

    async def refresh(
        self, session_id: str, *, principal: Principal, cursor: str | None = None,
        limit: int = 100, max_age: float = 0,
    ) -> "SessionDetail | dict[str, JsonValue]":
        """Read one session and timeline page; legacy display captures may opt into staleness."""
        self._ensure_open()
        if self._uses_turn_sessions:
            if isinstance(max_age, bool) or not isinstance(max_age, (int, float)) or max_age != 0:
                raise ValueError("Native session refresh requires max_age=0")
            return await self.history(session_id, principal=principal, cursor=cursor, limit=limit)
        return await self._agent_session_service().refresh(session_id, principal=principal, cursor=cursor, limit=limit, max_age=max_age)

    async def list(self, request: ListSessionRequest) -> Page[SessionView]:
        return await self._agent_session_service().list(request)

    async def history(
        self, session_id: str, *, principal: Principal, cursor: str | None = None, limit: int = 100,
    ) -> "Page[SessionHistoryItem] | dict[str, JsonValue]":
        if self._uses_turn_sessions:
            return await self._bind_native_session(session_id, principal=principal, local_workspace=False).history(
                cursor=cursor, limit=limit,
            )
        return await self._agent_session_service().history(session_id, principal=principal, cursor=cursor, limit=limit)

    async def timeline(
        self, session_id: str, *, principal: Principal, cursor: str | None = None, limit: int = 100,
    ) -> "Page[SessionTurn] | dict[str, JsonValue]":
        if self._uses_turn_sessions:
            return await self._bind_native_session(session_id, principal=principal, local_workspace=False).timeline(
                cursor=cursor, limit=limit,
            )
        return await self._agent_session_service().timeline(session_id, principal=principal, cursor=cursor, limit=limit)

    async def fork(self, agent_id: str, session_id: str, request: ForkSessionRequest) -> "Session[AppT]":
        self._ensure_open()
        view = await self._agent_session_service().fork(agent_id, session_id, request)
        return self._bind_session(view, request.principal)

    async def update(self, agent_id: str, session_id: str, request: UpdateSessionRequest) -> SessionView:
        self._ensure_open()
        return await self._agent_session_service().update(agent_id, session_id, request)

    async def close(self, session_id: str, request: CloseSessionRequest) -> SessionView:
        self._ensure_open()
        return await self._agent_session_service().close(session_id, request)


class RuntimeMetrics(RuntimeMetricsControl):
    """Aggregate metrics for producers created by this Runtime, not borrowed peers."""


__all__ = ["RuntimeAgents", "RuntimeExecutions", "RuntimeMetrics", "RuntimeSessions"]
