#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conversation-owned context selection and ordinary-turn admission requests."""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, RunContext

from ..capability import AgentContext
from ..core import ExecutionLineageKind
from ..core import agent_run_id as make_agent_run_id
from ..errors import AIError, ErrorCode
from ..storage import TurnCoordination
from ..execution import ExecutionRequest
from ..persistence import PersistenceDomain
from ..execution import ExecutionRecord, ExecutionStartReservation
from ..persistence.contracts import LoadedModelContext
from ..session import SessionRecord
from ..persistence.runs import AgentRunStore
from ..persistence.runs import RuntimeAgentRunStore, StateStepArchive

if TYPE_CHECKING:
    from ._run_hooks import AgentRunCapture

AppT = TypeVar("AppT")


class ConversationService(AbstractCapability[AgentContext[AppT]]):
    """Retain actual context for continuation and execution forks.

    Runtime confirms the candidate projection with the terminal execution.
    A complete configured cache may support a pending turn; the core owns
    admission eligibility, effects, fencing and durable reconciliation.
    """

    def __init__(self, capture: "AgentRunCapture") -> None:
        self._capture = capture

    id: str | None = "runtime.conversation"
    _capture: "AgentRunCapture | None" = None

    async def after_run(
        self,
        ctx: RunContext[AgentContext[AppT]],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        if self._capture is None:
            raise AIError(
                ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                safe_details={"phase": "conversation_checkpoint", "reason": "capture_missing_on_completion"},
            )
        await self._capture.after_run(ctx, result=result)
        await self._capture.context.save_checkpoint(
            ctx,
            messages=result.all_messages(),
            state="interrupted"
            if isinstance(result.output, DeferredToolRequests)
            else "complete",
        )
        return result

    async def on_run_error(
        self,
        ctx: RunContext[AgentContext[AppT]],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        if self._capture is None:
            raise AIError(
                ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                safe_details={"phase": "conversation_checkpoint", "reason": "capture_missing_on_failure"},
            ) from error
        self._capture.capture_interrupted_node()
        self._capture.recorder.finish_transcript(interrupted=True)
        await self._capture.context.save_checkpoint(
            ctx,
            messages=self._capture.live_messages or ctx.messages,
            state="interrupted",
        )
        raise error

    @classmethod
    async def prepare_turn(
        cls,
        request: ExecutionRequest,
        reservation: ExecutionStartReservation,
        session: SessionRecord | None,
        coordination: TurnCoordination | None,
        *,
        start_pending: Callable[
            [
                ExecutionRequest,
                ExecutionStartReservation,
                SessionRecord | None,
                TurnCoordination | None,
            ],
            Awaitable[str | None],
        ],
        dependency_hold_id: str | None,
    ) -> str | None:
        if (
            not reservation.execution.conversation
            or dependency_hold_id is not None
            or coordination is None
        ):
            return None
        return await start_pending(request, reservation, session, coordination)

    @classmethod
    async def _messages(
        cls,
        store: AgentRunStore,
        agent_run_id: str,
        *,
        include_interrupted: bool = False,
    ) -> list[ModelMessage]:
        checkpoint = await store.latest_checkpoint(
            agent_run_id=agent_run_id,
            include_interrupted=include_interrupted,
        )
        if checkpoint is None:
            raise LookupError(agent_run_id)
        return list(
            checkpoint.messages
            if checkpoint.context_messages is None
            else checkpoint.context_messages
        )

    @classmethod
    async def load_session_context(
        cls,
        *,
        execution: ExecutionRecord,
        session: SessionRecord | None,
        history_id: str,
        tenant_id: str,
        run_store: RuntimeAgentRunStore,
        conversation_archive: AgentRunStore,
    ) -> LoadedModelContext:
        if session is not None and session.history_quality == "unavailable":
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        if isinstance(conversation_archive, StateStepArchive):
            owner = history_id
        elif session is not None and session.continuation is not None:
            owner = session.continuation.agent_run_id
        else:
            return LoadedModelContext(())
        if (
            isinstance(run_store, RuntimeAgentRunStore)
            and session is not None
            and session.continuation is not None
        ):
            return await run_store.conversation_persistence.load_committed_conversation_context(
                agent_run_id=session.continuation.agent_run_id,
                checkpoint_sequence=session.continuation.checkpoint_sequence,
                projection_digest=session.continuation.projection_digest,
                tenant_id=tenant_id,
                include_content=execution.session_context == "all",
            )
        if execution.session_context == "current_turn":
            return LoadedModelContext(())
        return await run_store.load_loaded_model_context(
            PersistenceDomain.CONVERSATION, owner
        )

    @classmethod
    async def load_history(
        cls,
        execution: ExecutionRecord,
        *,
        session: SessionRecord | None,
        namespace: str,
        tenant_id: str,
        run_store: RuntimeAgentRunStore,
        execution_run_store: AgentRunStore,
        conversation_run_store: AgentRunStore,
        checkpoint_archive: AgentRunStore,
        load_execution: Callable[[str], Awaitable[ExecutionRecord | None]],
    ) -> list[object]:
        if not execution.conversation:
            return []
        if (
            execution.lineage_kind is ExecutionLineageKind.SESSION_RESUME
            and session is not None
            and (
                session.history_id is not None
                or (
                    session.continuation is not None
                    and session.continuation.history_id is not None
                )
            )
        ):
            history_id = session.history_id or session.continuation.history_id
            try:
                return [
                    message
                    async for message in run_store.conversation_persistence.iter_session_messages(
                        history_id,
                        tenant_id=tenant_id,
                    )
                ]
            except AIError as error:
                if error.code is ErrorCode.SESSION_HISTORY_UNAVAILABLE:
                    raise AIError(
                        ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                        safe_details={"phase": "execution_history", "reason": "session_history_missing"},
                    ) from error
                raise
        if execution.conversation_agent_run_id is not None:
            try:
                return list(
                    await cls._messages(
                        conversation_run_store,
                        execution.conversation_agent_run_id,
                        include_interrupted=True,
                    )
                )
            except LookupError as error:
                raise AIError(
                    ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                    safe_details={"phase": "execution_history", "reason": "conversation_run_history_missing"},
                ) from error
        if execution.fork_base_execution_id is None:
            return []
        base = await load_execution(execution.fork_base_execution_id)
        if base is not None and not base.conversation:
            raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
        if base is None or base.agent_run_seq < 1:
            raise AIError(
                ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                safe_details={"phase": "execution_history", "reason": "fork_base_history_missing"},
            )
        agent_run_id = make_agent_run_id(
            namespace=namespace,
            tenant_id=tenant_id,
            execution_id=base.execution_id,
            agent_run_seq=base.agent_run_seq,
        )
        if not base.durable_trace and base.session_id is None:
            execution_run_store = (checkpoint_archive if base.restart_checkpoints
                                   else conversation_run_store)
            if isinstance(execution_run_store, StateStepArchive):
                checkpoint = await execution_run_store.latest_checkpoint(
                    agent_run_id=agent_run_id
                )
                if checkpoint is None:
                    raise AIError(
                        ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                        safe_details={"phase": "execution_history", "reason": "fork_base_checkpoint_missing"},
                    )
                run = await execution_run_store.get_agent_run(agent_run_id=agent_run_id)
                if (
                    run is None
                    or checkpoint.agent_run_id != agent_run_id
                    or not await execution_run_store.verify_checkpoint_projection(
                        agent_run_id=agent_run_id,
                        checkpoint=checkpoint,
                    )
                    or await execution_run_store.transcript_message_count_for_run(run)
                    != len(checkpoint.messages)
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "conversation_history", "reason": "checkpoint_run_or_transcript_mismatch"},
                    )
                return list(
                    checkpoint.messages
                    if checkpoint.context_messages is None
                    else checkpoint.context_messages
                )
        elif not base.durable_trace and isinstance(
            conversation_run_store, StateStepArchive
        ):
            cursor = None if session is None else session.continuation
            if (
                cursor is None
                or cursor.history_id is None
                or cursor.message_count is None
                or cursor.checkpoint_sequence is None
                or cursor.projection_digest is None
                or cursor.agent_run_id != agent_run_id
            ):
                raise AIError(
                    ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                    safe_details={"phase": "execution_history", "reason": "committed_context_cursor_incomplete"},
                )
            try:
                context = (
                    await conversation_run_store.load_committed_session_model_context(
                        agent_run_id=agent_run_id,
                        checkpoint_sequence=cursor.checkpoint_sequence,
                        projection_digest=cursor.projection_digest,
                        tenant_id=tenant_id,
                    )
                )
                return list(context.model_messages())
            except AIError as error:
                if error.code is ErrorCode.SESSION_HISTORY_UNAVAILABLE:
                    raise AIError(
                        ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                        safe_details={"phase": "execution_history", "reason": "committed_session_context_missing"},
                    ) from error
                raise
        try:
            return list(await cls._messages(execution_run_store, agent_run_id))
        except LookupError as error:
            raise AIError(
                ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
                safe_details={"phase": "execution_history", "reason": "execution_run_history_missing"},
            ) from error


__all__ = ["ConversationService"]
