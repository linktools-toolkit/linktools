#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared per-run capture for independently bound native persistence features."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic_ai import CallToolsNode, ModelRequestNode
from pydantic_ai.capabilities import AbstractCapability, AgentNode, CapabilityOrdering, NodeResult
from pydantic_ai.capabilities.abstract import WrapRunHandler
from pydantic_ai.messages import ModelMessage, ModelRequest, RetryFeedbackPart, ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.tools import RunContext as PydanticRunContext

from ..errors import AIError, ErrorCode
from ..spec import CapabilityRef
from ._agent_run_recorder import AgentRunRecorder
from ._run_context import RunContextCapture
from ..capability.steps import StepRunRegistration
from ..persistence.runs import AgentRunRecord, OfficialStepReader


@dataclass(kw_only=True, eq=False)
class AgentRunCapture(AbstractCapability[None]):
    """Share raw run capture and safety facts between independent native features."""

    recorder: AgentRunRecorder = field(repr=False, compare=False)
    agent_id: str
    agent_run_id: str
    parent_agent_run_id: str | None = None
    initial_output_retries_used: int = 0
    metadata: dict[str, str] = field(default_factory=dict)
    id: str | None = field(
        default="linktools.ai.run-capture",
        init=False,
        repr=False,
        compare=False,
    )
    producer_guard: Callable[[], Awaitable[None]] | None = field(
        default=None, repr=False, compare=False,
    )
    deferred_pause_sink: Callable[[int], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    deferred_capability_refs: dict[str, CapabilityRef] = field(default_factory=dict, repr=False, compare=False)
    native_registration: StepRunRegistration | None = field(default=None, repr=False, compare=False)
    _registered: bool = field(default=False, init=False)
    _finished: bool = field(default=False, init=False)
    _captured_request: ModelMessage | None = field(default=None, init=False)
    _last_observed_step_index: int | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _live_messages: Sequence[ModelMessage] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    _pending_tool_node: tuple[PydanticRunContext[None], int] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    _counted_tool_request: ModelRequest | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    context: RunContextCapture = field(init=False, repr=False)

    @property
    def live_messages(self) -> Sequence[ModelMessage] | None:
        return self._live_messages

    def __post_init__(self) -> None:
        self.context = RunContextCapture(
            self.recorder, self.agent_run_id, self.agent_id, self.parent_agent_run_id,
            output_retries_used=self.initial_output_retries_used,
        )
        if not isinstance(self.recorder, AgentRunRecorder):
            raise TypeError("recorder must be AgentRunRecorder")
        if not self.agent_run_id or self.recorder.agent_run_id != self.agent_run_id:
            raise ValueError("Runtime AgentRun identity is invalid")

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")

    async def wrap_run(
        self, ctx: PydanticRunContext[None], *, handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        try:
            return await handler()
        finally:
            self._live_messages = None
            self._pending_tool_node = None
            self._captured_request = None
            self._counted_tool_request = None
            self.context.release_working_set()

    async def before_run(self, ctx: PydanticRunContext[None]) -> None:
        if self._registered:
            return
        self._live_messages = ctx.messages
        if self.native_registration is not None:
            source = await self.native_registration.prepare_registration(conversation_id=ctx.conversation_id)
            self.recorder.stage_run_source(source)
        if self.native_registration is not None and self.native_registration.share_started:
            try:
                await self.native_registration.prepare_started(conversation_id=ctx.conversation_id, step_index=ctx.run_step)
            except BaseException:
                await self.recorder.register_agent_run(OfficialStepReader.project_run(
                    self.native_registration.prepare(conversation_id=ctx.conversation_id),
                ))
                self.context.start()
                self._registered = True
                raise
        await self.recorder.register_agent_run(
            OfficialStepReader.project_run(self.native_registration.prepare(conversation_id=ctx.conversation_id))
            if self.native_registration is not None else AgentRunRecord(
                agent_run_id=self.agent_run_id,
                agent_conversation_id=ctx.conversation_id,
                parent_agent_run_id=self.parent_agent_run_id,
                agent_id=self.agent_id,
                metadata=dict(self.metadata),
                started_at=datetime.now(timezone.utc),
            )
        )
        self.context.start()
        self._registered = True

    async def before_model_request(
        self,
        ctx: PydanticRunContext[None],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self.context.output_retries_used = self.initial_output_retries_used + ctx.retry
        if self.producer_guard is not None:
            await self.producer_guard()
        await self.before_run(ctx)
        self._live_messages = ctx.messages
        if (ctx.messages and isinstance(ctx.messages[-1], ModelRequest)
                and self._captured_request is not ctx.messages[-1]):
            initial_request = self._captured_request is None
            self._captured_request = ctx.messages[-1]
            # Deferred results can extend the initial request after before_run.
            # Compare only the first actual request at its model boundary.
            if not initial_request or not self.recorder.request_already_captured(ctx.messages):
                self.recorder.append_transcript_message(ctx.messages[-1])
        return request_context

    async def before_node_run(
        self, ctx: PydanticRunContext[None], *, node: AgentNode[None],
    ) -> AgentNode[None]:
        self._live_messages = ctx.messages
        self._pending_tool_node = (ctx, len(ctx.messages)) if isinstance(node, CallToolsNode) else None
        return node

    def _capture_output_retries(self, ctx: PydanticRunContext[None], request: ModelRequest) -> None:
        if self._counted_tool_request is request:
            return
        output_tools = {name for name, tool in ctx.tools.items() if tool.kind == "output"}
        self.context.output_retries_used += sum(
            isinstance(part, ToolReturnPart)
            and part.tool_name in output_tools and part.outcome == "retried"
            for part in request.parts
        )
        self._counted_tool_request = request

    def capture_interrupted_node(self) -> None:
        """Capture only settled returns appended by the active tool batch."""
        pending = self._pending_tool_node
        if pending is not None:
            ctx, start = pending
            self._live_messages = ctx.messages
            if len(ctx.messages) > start and isinstance(request := ctx.messages[start], ModelRequest):
                self._capture_output_retries(ctx, request)
                self._pending_tool_node = None

    def checkpoint_output_retries_used(self) -> int:
        """Include current partial returns before a checkpoint owner writes."""
        self.capture_interrupted_node()
        return self.context.output_retries_used

    async def after_node_run(
        self,
        ctx: PydanticRunContext[None],
        *,
        node: AgentNode[None],
        result: NodeResult[None],
    ) -> NodeResult[None]:
        self._live_messages = ctx.messages
        self._last_observed_step_index = ctx.run_step
        if isinstance(node, CallToolsNode):
            pending = self._pending_tool_node
            request = result.request if isinstance(result, ModelRequestNode) else (
                ctx.messages[pending[1]] if pending is not None and len(ctx.messages) > pending[1] else None
            )
            if isinstance(request, ModelRequest):
                # Settled output retries also precede a co-emitted approval pause.
                # Observing their durable parts does not force model streaming.
                self._capture_output_retries(ctx, request)
            self._pending_tool_node = None
        if isinstance(result, ModelRequestNode):
            for part in result.request.parts:
                if isinstance(part, RetryFeedbackPart) and part.retry.attempt is not None:
                    self.context.output_retries_used = self.initial_output_retries_used + part.retry.attempt
        return result

    async def after_run(
        self,
        ctx: PydanticRunContext[None],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        if self._finished:
            return result
        self._live_messages = result.all_messages()
        self.recorder.finish_transcript()
        interrupted = isinstance(result.output, DeferredToolRequests)
        if interrupted:
            if self._last_observed_step_index is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "interrupted_run_checkpoint", "reason": "last_observed_step_missing"},
                )
            if self.deferred_pause_sink is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            pending_ids = {call.tool_call_id for call in (*result.output.approvals, *result.output.calls)}
            for call_id in tuple(self.deferred_capability_refs):
                if call_id not in pending_ids:
                    del self.deferred_capability_refs[call_id]
            self.deferred_pause_sink(self._last_observed_step_index)
            await self.context.save_checkpoint(ctx, messages=result.all_messages(), state="interrupted")
        self._finished = True
        return result

    async def on_run_error(
        self,
        ctx: PydanticRunContext[None],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        self.capture_interrupted_node()
        self.recorder.finish_transcript(interrupted=True)
        raise error


    def remember_context_projection(
        self,
        source: Sequence[ModelMessage],
        projected: Sequence[ModelMessage] | None,
    ) -> None:
        self.recorder.remember_context_projection(source, projected)


__all__ = ["AgentRunCapture"]
