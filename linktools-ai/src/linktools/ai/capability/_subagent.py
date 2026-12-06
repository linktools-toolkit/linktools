#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vendor-neutral Subagent discovery and delegation capability."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, Protocol, TypedDict

from pydantic import JsonValue as PydanticJsonValue
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.tools import RunContext as PydanticRunContext, ToolReturn
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from ..core import JsonValue, Principal, validate_user_prompt
from ..errors import AIError, ErrorCode
from ..model.messages import TOOL_DELIVERY_METADATA_KEY
from ..spec import SubagentRef
from ._context import AgentContext
from ._tool_signal import ToolCallFailed, ToolCallRetry, _MAX_MESSAGE_LENGTH
from ._tool_metadata import _registered_preview, tool_metadata

SUBAGENT_CAPABILITY_ID = "linktools.ai.subagents"


class _DelegatedTaskPromptError(AIError):
    pass


class SubagentDelegate(Protocol):
    async def __call__(
        self,
        ref: "SubagentRef",
        task: str,
        *,
        files: tuple[str, ...],
        invocation_id: str,
    ) -> "dict[str, JsonValue]": ...


@dataclass(frozen=True, slots=True)
class SubagentFailure:
    """The exact authorized invocation whose child has failed.

    The error code and optional stop reason explain why the child stopped.
    Neither establishes whether its work was delivered.
    """

    principal: Principal
    parent_execution_id: str
    invocation_id: str
    child_execution_id: str
    stop_reason: str | None = None
    error_code: str | None = None


class SubagentFailureProjection(Protocol):
    """Read confirmed facts of this invocation; never perform effects or return secrets."""

    async def __call__(self, failure: SubagentFailure, /) -> str | dict[str, JsonValue] | None:
        """Return short text, confirmed JSON object fields, or None.

        JSON fields are added alongside the reserved `error` field. Include
        `delivery` with the frozen requested count and confirmed delivered
        count for mixed delivery. The SDK sets `delivery_status`; do not set it
        yourself. Provide only model-safe facts, no credentials, signed URLs
        or raw diagnostics. Structured details are limited to 64 KiB of JSON.
        """
        ...


@dataclass(frozen=True, slots=True)
class SubagentResult:
    """Authorized terminal child output for a read-only host projection."""

    principal: Principal
    parent_execution_id: str
    invocation_id: str
    child_execution_id: str
    subagent_id: str
    output: JsonValue


class SubagentBusinessStatus(TypedDict):
    code: str
    reason: NotRequired[str]


class SubagentDelivery(TypedDict):
    requested: int
    delivered: int


class SubagentResultDetails(TypedDict, total=False):
    business_status: SubagentBusinessStatus
    delivery: SubagentDelivery


class SubagentResultProjection(Protocol):
    """Project confirmed facts deterministically from the admitted invocation."""

    async def __call__(self, result: SubagentResult, /) -> SubagentResultDetails | None:
        """Return model-safe status or coverage. Do not perform effects."""
        ...


class SubagentCapability(AbstractCapability[AgentContext[object]]):
    def __init__(
        self,
        refs: "Sequence[SubagentRef]",
        delegate: SubagentDelegate,
        descriptions: "Mapping[str, str | None] | None" = None,
        *,
        _default_ref: SubagentRef | None = None,
        _wrap_toolset: Callable[
            ["SubagentCapability", FunctionToolset[AgentContext[object]]], AbstractToolset[AgentContext[object]],
        ] | None = None,
    ) -> None:
        self.id = SUBAGENT_CAPABILITY_ID
        ordered = tuple(sorted(refs, key=lambda item: item.id))
        ids = tuple(item.id for item in ordered)
        if len(ids) != len(set(ids)):
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        metadata = {} if descriptions is None else dict(descriptions)
        if any(
            key not in ids
            or value is not None
            and (not isinstance(value, str) or not 1 <= len(value) <= 1024)
            for key, value in metadata.items()
        ):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        self._refs = ordered
        self._by_id = {item.id: item for item in ordered}
        self._descriptions = metadata
        self._delegate = delegate
        self._default_ref = _default_ref
        self._wrap_toolset = _wrap_toolset

    def get_toolset(self) -> AbstractToolset[AgentContext[object]]:
        toolset = FunctionToolset[AgentContext[object]](id=self.id)

        @toolset.tool(
            metadata=tool_metadata(
                plan_safe=True,
                compaction_keep_result=True,
            )
        )
        async def list_subagents(
            _ctx: PydanticRunContext[AgentContext[object]],
        ) -> list[dict[str, str]]:
            """List available subagents. Copy a returned id into delegate_task."""
            return await self.list_subagents()

        async def delegate_task(
            ctx: PydanticRunContext[AgentContext[object]],
            task: str,
            id: str | None = None,
            files: tuple[str, ...] = (),
        ) -> dict[str, PydanticJsonValue] | ToolReturn:
            """Delegate one task and an explicit file subset to a subagent.

            Args:
                id: Exact target subagent ID, not its display name or a task ID. Use it directly if known; otherwise call list_subagents. Omit to inherit this Agent's configuration.
                task: Goal, constraints, findings, and deliverable. Include references instead of pasting file contents.
                files: Workspace-relative paths of files to transfer, not references. Omit if none.
            """
            if not ctx.tool_call_id:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "subagent_invocation", "reason": "tool_call_id_missing",
                })
            return await self.invoke_delegate_tool(
                id, task, files=files, invocation_id=ctx.tool_call_id,
            )

        if self._default_ref is None:
            async def delegate_named_task(
                ctx: PydanticRunContext[AgentContext[object]],
                id: str,
                task: str,
                files: tuple[str, ...] = (),
            ) -> dict[str, PydanticJsonValue] | ToolReturn:
                return await delegate_task(ctx, task, id, files)

            delegate_named_task.__doc__ = (delegate_task.__doc__ or "").replace(
                " Omit to inherit this Agent's configuration.", "",
            )
            toolset.add_function(
                delegate_named_task, name="delegate_task",
                metadata=tool_metadata(compaction_keep_result=True, base=_registered_preview("id")),
            )
        else:
            toolset.add_function(
                delegate_task, metadata=tool_metadata(compaction_keep_result=True, base=_registered_preview("id")),
            )

        return toolset if self._wrap_toolset is None else self._wrap_toolset(self, toolset)

    async def invoke_delegate_tool(
        self, subagent_id: str | None, task: str, *, files: Sequence[str],
        invocation_id: str, delegate: SubagentDelegate | None = None,
    ) -> dict[str, PydanticJsonValue] | ToolReturn:
        try:
            result = await self.delegate_task(
                subagent_id,
                task,
                files=files,
                invocation_id=invocation_id,
                _delegate=delegate,
            )
            return self.project_tool_return(result)
        except _DelegatedTaskPromptError as error:
            raise ToolCallRetry(
                "The delegated task exceeds the allowed prompt size. Shorten the "
                "task and retry."
            ) from error
        except AIError as error:
            if error.code is ErrorCode.TOOL_EXECUTION_FAILED:
                raise ToolCallFailed(self.format_failure(error, subagent_id=subagent_id)) from error
            if error.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID:
                raise ToolCallRetry(
                    "id: The requested subagent ID is not available. Call "
                    "list_subagents and retry with a returned ID."
                ) from error
            if error.code is ErrorCode.REQUEST_FIELD_INVALID:
                field = error.safe_details.get("field")
                if field == "subagent_id":
                    message = (
                        "id: The subagent ID is invalid. Call list_subagents and retry "
                        "with a returned ID."
                    )
                elif field == "task":
                    message = (
                        "The delegated task is invalid. Provide a non-empty task "
                        "and retry."
                    )
                elif field == "files":
                    index = error.safe_details.get("input_index")
                    location = f"files[{index}]" if type(index) is int and index >= 0 else "files"
                    message = (
                        f"{location}: The delegated files are invalid. Provide non-empty "
                        "workspace file paths or omit files and retry."
                    )
                else:
                    raise ToolCallFailed(self.format_failure(error, subagent_id=subagent_id)) from error
                raise ToolCallRetry(message) from error
            raise

    @staticmethod
    def project_tool_return(result: dict[str, JsonValue]) -> dict[str, PydanticJsonValue] | ToolReturn:
        """Build one tool return shape for live execution and durable reconstruction."""
        delivery = result.get("delivery")
        if isinstance(delivery, dict):
            requested, delivered = delivery.get("requested"), delivery.get("delivered")
            if type(requested) is int and type(delivered) is int and 0 < delivered < requested:
                return ToolReturn(return_value=result, metadata={TOOL_DELIVERY_METADATA_KEY: delivery})
        return result

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_instructions(self) -> str | None:
        if not self._refs:
            return None
        lines = [
            "The following subagents are available for delegated tasks.",
            "Use `delegate_task` when a listed subagent is better suited to the task.",
        ]
        if self._default_ref is not None:
            lines.append("Omit `id` to delegate using this Agent's configuration.")
        lines.extend(
            f"- {ref.id}: {self._description(ref.id)}"
            for ref in self._refs
        )
        return "\n".join(lines)

    async def list_subagents(self) -> "list[dict[str, str]]":
        return [
            {
                "id": ref.id,
                "description": self._description(ref.id),
            }
            for ref in self._refs
        ]

    def _description(self, subagent_id: str) -> str:
        if subagent_id not in self._descriptions:
            return f"Available subagent {subagent_id}"
        description = self._descriptions[subagent_id]
        if description is None:
            return f"Subagent {subagent_id} is currently unavailable"
        return description

    async def delegate_task(
        self,
        subagent_id: str | None,
        task: str,
        *,
        files: Sequence[str] = (),
        invocation_id: str,
        _delegate: SubagentDelegate | None = None,
    ) -> "dict[str, JsonValue]":
        if subagent_id is not None and (not isinstance(subagent_id, str) or not subagent_id.strip()):
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "subagent_id"},
            )
        if not isinstance(task, str) or not task.strip():
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "task"},
            )
        try:
            validate_user_prompt(task)
        except AIError as error:
            if error.code is ErrorCode.PROMPT_TOO_LARGE:
                raise _DelegatedTaskPromptError(ErrorCode.PROMPT_TOO_LARGE) from error
            raise
        if not isinstance(invocation_id, str) or not invocation_id.strip():
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "subagent_invocation", "reason": "invocation_id_missing_or_invalid",
            })
        if not isinstance(files, Sequence) or isinstance(
            files,
            (str, bytes, bytearray),
        ):
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "files"},
            )
        paths = tuple(files)
        for index, path in enumerate(paths):
            if not isinstance(path, str) or not path:
                raise AIError(
                    ErrorCode.REQUEST_FIELD_INVALID,
                    safe_details={"field": "files", "input_index": index},
                )
        ref = self._default_ref if subagent_id is None else self._by_id.get(subagent_id)
        if ref is None:
            raise AIError(
                ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                safe_details={"subagent_id": subagent_id},
            )
        result = await (self._delegate if _delegate is None else _delegate)(
            ref,
            task.strip(),
            files=paths,
            invocation_id=invocation_id,
        )
        if not isinstance(result, dict):
            raise AIError(ErrorCode.INTERNAL_ERROR, safe_details={"phase": "subagent_delegate", "reason": "invalid_result_type"})
        return result


    @classmethod
    def format_failure(
        cls, error: AIError, *, subagent_id: str | None, supplement: str | None = None,
        partial_delivery: bool = False,
    ) -> str:
        def diagnostic_value(value: object) -> str | None:
            if not isinstance(value, str) or not value:
                return None
            if not value.isprintable() or "://" in value or len(json.dumps(value, ensure_ascii=False)) > 130:
                return "[omitted]"
            return value

        outer = error.safe_details
        identity = diagnostic_value(outer.get("subagent_id", subagent_id))
        subject = f"Subagent {identity!r}" if identity is not None else "The delegated subagent"
        cancelled = outer.get("status") == "CANCELLED"
        raw_code = outer.get("error_code", error.code.value)
        try:
            code = ErrorCode(raw_code).value
        except (TypeError, ValueError):
            code = ErrorCode.TOOL_EXECUTION_FAILED.value
        details = outer.get("safe_error_details", outer)
        details = details if isinstance(details, Mapping) else {}
        projected = {}
        execution_id = diagnostic_value(outer.get("execution_id"))
        if execution_id is not None:
            projected["execution_id"] = execution_id
        # These fields are owner-authored diagnostics, not arbitrary exception
        # text. Even this projection must not forward URLs or unbounded values.
        for key in ("reason", "mime_type", "input_kind", "field", "phase",
                    "provider", "api", "model_identity", "model_name"):
            value = diagnostic_value(details.get(key))
            if value is not None:
                projected[key] = value
        for key in ("model_request_seq", "stream_attempt_seq", "stream_attempt_count"):
            value = details.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 2 ** 63:
                projected[key] = value
        description = "was cancelled" if cancelled else f"failed with {code}"
        message = (f"{subject} {description} after delivering part of the requested work."
                   if partial_delivery else f"{subject} {description} and produced no result.")
        if projected:
            message += " Details: " + json.dumps(projected, ensure_ascii=False, separators=(",", ":")) + "."
        message += (" Use only the confirmed results. Do not claim the remaining work was completed."
                    if partial_delivery else
                    " Do not infer findings or claim completion from this missing result. "
                    "If the task depends on this work, resolve or report the failure.")
        if not cancelled and supplement and supplement.isprintable() and "://" not in supplement:
            confirmed = f" Confirmed before failure: {supplement}"
            if len(message) + len(confirmed) <= _MAX_MESSAGE_LENGTH:
                return message + confirmed
        return message


__all__ = ["SUBAGENT_CAPABILITY_ID", "SubagentCapability", "SubagentDelegate",
           "SubagentFailure", "SubagentFailureProjection", "SubagentResult", "SubagentResultDetails",
           "SubagentResultProjection", "SubagentBusinessStatus", "SubagentDelivery"]
