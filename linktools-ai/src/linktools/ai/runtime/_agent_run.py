#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local AgentRun execution primitives."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from ..core import JsonValue
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..persistence import PersistenceDomain
from ..persistence.runs import AgentRunCheckpoint, AgentRunRecord, CheckpointPersistence
from ..persistence.contracts import ExecutionTerminalPublication
from ..execution import ExecutionRecord
from ..persistence.runs import ExecutionTerminalSealPlan


_FAILURE_SUMMARY = "local_worker_failure_summary"


@dataclass(frozen=True, slots=True)
class _WorkerFailure:
    code: ErrorCode
    safe_details: Mapping[str, JsonValue]
    diagnostics: ErrorDiagnostics | None = None
    category: str | None = None
    retryable: bool | None = None
    operation_id: str | None = None

    def __post_init__(self) -> None:
        diagnostics = self.diagnostics
        if diagnostics is not None and (diagnostics.exception_chain is not None or diagnostics.traceback is not None):
            object.__setattr__(self, "diagnostics", replace(
                diagnostics, exception_chain=None, traceback=None,
                content_omission_reason=diagnostics.content_omission_reason or _FAILURE_SUMMARY,
            ))

    @classmethod
    def capture(
        cls, execution_id: str, error: BaseException, *, phase: str | None = None,
        fallback_phase: str = "local_execution_worker",
    ) -> "_WorkerFailure":
        if isinstance(error, AIError):
            details = dict(error.safe_details)
            if phase is not None:
                details["phase"] = phase
            details["execution_id"] = execution_id
            return cls(
                error.code, details, error.diagnostics, error.category, error.retryable, error.operation_id,
            )
        return cls(
            ErrorCode.INTERNAL_ERROR,
            {"phase": fallback_phase if phase is None else phase, "execution_id": execution_id},
            ErrorDiagnostics.from_omitted_exception_summary(error, content_omission_reason=_FAILURE_SUMMARY),
        )


class _AgentRunLifecycle(Protocol):
    def execution_producer_generation(
        self, agent_run_id: str, *, execution_id: str,
    ) -> int | None: ...
    def latest_local_producer_generation(self, *, execution_id: str) -> int | None: ...
    async def materialize_conversation(self, *, agent_run_id: str) -> None: ...
    async def materialize_from_recovery(
        self,
        *,
        target: PersistenceDomain,
        agent_run_id: str,
        execution_id: "str | None" = None,
    ) -> None: ...
    @property
    def checkpoint_persistence(self) -> CheckpointPersistence: ...
    async def verify_terminal_attempts(
        self,
        *,
        candidate_agent_run_ids: tuple[str, ...],
        required_agent_run_id: str | None,
    ) -> None: ...
    async def release_staging_many(
        self,
        *,
        candidate_agent_run_ids: tuple[str, ...],
        execution_id: "str | None" = None,
    ) -> None: ...
    async def capture_agent_run_checkpoint_payload(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        include_interrupted: bool = False,
    ) -> bytes | None: ...
    async def decode_agent_run_checkpoint_payload(
        self, content: bytes, *, agent_run_id: str, producer_generation: int,
    ) -> tuple[AgentRunRecord, AgentRunCheckpoint | None]: ...
    def trace_buffer_failure_settled(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
    ) -> bool: ...
    async def settle_trace_buffer_failure(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        error: BaseException,
    ) -> bool: ...
    async def flush_execution_projection(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int | None = None,
    ) -> None: ...
    async def discard_revoked_producer_staging(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        terminal_execution: ExecutionRecord | None = None,
        terminal_publication: ExecutionTerminalPublication | None = None,
        settle_cleanup: bool = False,
    ) -> None: ...
    async def wait_projection_flight(self, agent_run_id: str) -> None: ...
    async def prepare_execution_terminal_seal(
        self,
        *,
        execution_id: str,
        agent_run_ids: Sequence[str],
        binding_digest: str,
    ) -> ExecutionTerminalSealPlan: ...
    async def finalize_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None: ...
    async def reconcile_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None: ...
    async def discard_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None: ...
