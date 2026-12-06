#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cold progress reconstructed only from a complete owned Step lifecycle."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from ..core import ExecutionEventType, ExecutionStatus, Principal
from ..errors import AIError, ErrorCode

if TYPE_CHECKING:
    from ._service_api import ExecutionService, ExecutionTraceItem, ExecutionTreeEvent, ExecutionView

_ACTIVE = frozenset({ExecutionStatus.STARTED, ExecutionStatus.CANCELLING, ExecutionStatus.FINALIZING})
_INACTIVE = frozenset({
    ExecutionStatus.PENDING_START, ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
})
_ACTIVE_EXECUTION_LIMIT = 16
_PROGRESS_PAGE_LIMIT = 200


@dataclass(frozen=True, slots=True)
class ExecutionActiveModelRequest:
    model_request_seq: int
    started_at: datetime


@dataclass(frozen=True, slots=True)
class ExecutionActiveToolCall:
    call_id: str
    tool_name: str
    model_request_seq: int | None
    started_at: datetime


@dataclass(frozen=True, slots=True)
class ExecutionActiveOperations:
    """Current run activity; None means coverage is not established."""

    execution_id: str
    agent_run_seq: int
    model_requests: tuple[ExecutionActiveModelRequest, ...] | None
    tool_calls: tuple[ExecutionActiveToolCall, ...] | None


def _summarize(
    view: "ExecutionView", rows: tuple["ExecutionTraceItem", ...],
) -> ExecutionActiveOperations:
    active_models: dict[int, ExecutionActiveModelRequest] = {}
    active_tools: dict[str, ExecutionActiveToolCall] = {}
    unknown_effects: set[str] = set()
    tools_known = True
    models_known = True

    # Step sequence expresses ownership order even if producers share a timestamp.
    for item in sorted(rows, key=lambda row: row.step_event_seq):
        payload = item.payload
        if (item.execution_id != view.execution_id or not isinstance(payload, Mapping)
                or payload.get("agent_run_seq") != view.agent_run_seq):
            return ExecutionActiveOperations(view.execution_id, view.agent_run_seq, None, None)

        kind, status = payload.get("kind"), payload.get("status")
        seq = payload.get("model_request_seq")
        model_seq = seq if type(seq) is int and seq > 0 else None
        if kind == "MODEL_REQUEST":
            when = payload.get("occurred_at")
            if model_seq is None or model_seq in active_models or not isinstance(when, str):
                models_known = False
            else:
                active_models[model_seq] = ExecutionActiveModelRequest(model_seq, datetime.fromisoformat(when))
        elif kind == "MODEL_RESPONSE":
            if model_seq is None or active_models.pop(model_seq, None) is None:
                models_known = False
        elif kind == "TOOL_CALL":
            call_id, name, when = (payload.get(key) for key in ("tool_call_id", "tool_name", "occurred_at"))
            if not isinstance(call_id, str) or call_id in active_tools or not isinstance(name, str) or not isinstance(when, str):
                tools_known = False
            else:
                active_tools[call_id] = ExecutionActiveToolCall(call_id, name, model_seq, datetime.fromisoformat(when))
        elif kind in {"TOOL_RESULT", "TOOL_ERROR"}:
            call_id = payload.get("tool_call_id")
            if status == "EFFECT_UNKNOWN":
                # This condition may reconcile within the same run; only its
                # authoritative terminal Step may remove the uncertain effect.
                if isinstance(call_id, str) and call_id in active_tools:
                    unknown_effects.add(call_id)
                else:
                    tools_known = False
            elif not isinstance(call_id, str) or call_id not in active_tools:
                tools_known = False
            else:
                del active_tools[call_id]
                unknown_effects.discard(call_id)

    return ExecutionActiveOperations(
        view.execution_id, view.agent_run_seq,
        tuple(active_models.values()) if models_known else None,
        tuple(active_tools.values()) if tools_known and not unknown_effects else None,
    )


async def capture_active_operations(
    service: "ExecutionService", nodes: tuple["ExecutionView", ...], *, principal: Principal,
) -> tuple[ExecutionActiveOperations, ...]:
    result: list[ExecutionActiveOperations] = []
    remaining = _ACTIVE_EXECUTION_LIMIT
    for view in nodes:
        if view.status in _INACTIVE:
            result.append(ExecutionActiveOperations(view.execution_id, view.agent_run_seq, (), ()))
            continue
        if view.status in _ACTIVE and view.agent_run_seq and remaining:
            remaining -= 1
            try:
                page = await service.trace(
                    view.execution_id, principal=principal,
                    agent_run_seq=view.agent_run_seq, limit=_PROGRESS_PAGE_LIMIT,
                )
            except AIError as error:
                if error.code is not ErrorCode.EXECUTION_HISTORY_UNAVAILABLE:
                    raise
            else:
                if page.items and page.next_cursor is None:
                    result.append(_summarize(view, page.items))
                    continue
        result.append(ExecutionActiveOperations(view.execution_id, view.agent_run_seq, None, None))
    return tuple(result)


_TOOL_PROGRESS_FIELDS = frozenset({
    "agent_run_seq", "call_id", "tool_call_id", "tool_model_request_seq", "tool_name", "tool_position",
    "started_at", "finished_at", "duration_ms", "status", "error_code",
})


def project_progress_event(item: "ExecutionTreeEvent") -> "ExecutionTreeEvent":
    event = item.event
    if (event.event_type not in {ExecutionEventType.TOOL_CALL_STARTED, ExecutionEventType.TOOL_CALL_FINISHED}
            or not isinstance(event.payload, Mapping)):
        return item
    return replace(item, event=replace(event, payload={
        key: value for key, value in event.payload.items() if key in _TOOL_PROGRESS_FIELDS
    }))
