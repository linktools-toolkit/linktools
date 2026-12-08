#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vendor-neutral Subagent discovery and delegation capability."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from pydantic import JsonValue as PydanticJsonValue
from pydantic_ai.tools import RunContext as PydanticRunContext
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from ..core import JsonValue, validate_user_prompt
from ..errors import AIError, ErrorCode
from ..spec import SubagentRef
from ._base import BaseCapability
from ._tool_prompt import ToolUsage
from ._context import AgentContext
from ._tool_signal import ToolCallFailed, ToolCallRetry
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


class SubagentCapability(BaseCapability[AgentContext[object]]):
    def __init__(
        self,
        refs: "Sequence[SubagentRef]" = (),
        delegate: SubagentDelegate | None = None,
        descriptions: "Mapping[str, str | None] | None" = None,
        *,
        allow_files: bool = False,
        _default_ref: SubagentRef | None = None,
        _wrap_toolset: Callable[
            ["SubagentCapability", FunctionToolset[AgentContext[object]]], AbstractToolset[AgentContext[object]],
        ] | None = None,
    ) -> None:
        self.id = "runtime.subagents" if delegate is None else SUBAGENT_CAPABILITY_ID
        if delegate is None and (refs or descriptions or _default_ref is not None or _wrap_toolset is not None):
            raise TypeError("configured subagent targets require a delegate")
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
        if not isinstance(allow_files, bool):
            raise TypeError("allow_files must be bool")
        self._allow_files = allow_files
        self._default_ref = _default_ref
        self._wrap_toolset = _wrap_toolset

    @property
    def is_runtime_declaration(self) -> bool:
        """Whether this capability provides host configuration rather than its own delegate."""
        return self._delegate is None

    def for_runtime(
        self, refs: Sequence[SubagentRef], delegate: SubagentDelegate, *,
        descriptions: Mapping[str, str | None], default_ref: SubagentRef,
        wrap_toolset: Callable[
            ["SubagentCapability", FunctionToolset[AgentContext[object]]], AbstractToolset[AgentContext[object]],
        ] | None,
    ) -> "SubagentCapability":
        """Attach Runtime's admitted subagents and dispatcher without mutating the declaration."""
        if not self.is_runtime_declaration:
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        return SubagentCapability(
            refs, delegate, descriptions, allow_files=self._allow_files,
            _default_ref=default_ref, _wrap_toolset=wrap_toolset,
        )

    def get_toolset(self) -> AbstractToolset[AgentContext[object]] | None:
        if self.is_runtime_declaration:
            return None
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

        async def invoke(
            ctx: PydanticRunContext[AgentContext[object]], task: str, id: str | None,
            files: tuple[str, ...] | None = None,
        ) -> dict[str, PydanticJsonValue]:
            if not ctx.tool_call_id:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "subagent_invocation", "reason": "tool_call_id_missing",
                })
            return await self.invoke_delegate_tool(
                id, task, files=files, invocation_id=ctx.tool_call_id,
            )

        async def delegate_task(
            ctx: PydanticRunContext[AgentContext[object]],
            task: str,
            id: str | None = None,
            files: tuple[str, ...] = (),
        ) -> dict[str, PydanticJsonValue]:
            return await invoke(ctx, task, id, files)

        if not self._allow_files:
            if self._default_ref is None:
                async def delegate_named_without_files(
                    ctx: PydanticRunContext[AgentContext[object]], id: str, task: str,
                ) -> dict[str, PydanticJsonValue]:
                    return await invoke(ctx, task, id)

                tool = delegate_named_without_files
            else:
                async def delegate_without_files(
                    ctx: PydanticRunContext[AgentContext[object]], task: str, id: str | None = None,
                ) -> dict[str, PydanticJsonValue]:
                    return await invoke(ctx, task, id)

                tool = delegate_without_files
        elif self._default_ref is None:
            async def delegate_named_task(
                ctx: PydanticRunContext[AgentContext[object]],
                id: str,
                task: str,
                files: tuple[str, ...] = (),
            ) -> dict[str, PydanticJsonValue]:
                return await delegate_task(ctx, task, id, files)

            tool = delegate_named_task
        else:
            tool = delegate_task

        id_description = (
            "Exact target subagent ID, not its display name or a task ID. Use it directly if known;"
            " otherwise call list_subagents."
        )
        if self._default_ref is not None:
            id_description += " Omit to inherit this Agent's configuration."
        doc = [
            ("Delegate one task and an explicit file subset to a subagent."
             if self._allow_files else "Delegate one task to a subagent."),
            "",
            "An optional data object contains confirmed fields recorded by that subagent,",
            "even if the execution failed. An absent data member means no data was reported",
            "for this outcome. Null (for data or for a field) means unavailable, not empty.",
            "Treat execution status and formal output separately from the recorded fields.",
            "",
            "Args:",
            f"    id: {id_description}",
            "    task: Goal, constraints, findings, and deliverable. Include references instead of pasting file contents.",
        ]
        if self._allow_files:
            doc.append("    files: Workspace-relative paths of files to transfer, not references. Omit if none.")
        tool.__doc__ = "\n".join(doc)
        toolset.add_function(
            tool, name="delegate_task", metadata=tool_metadata(compaction_keep_result=True, base=_registered_preview("id")),
        )

        return toolset if self._wrap_toolset is None else self._wrap_toolset(self, toolset)

    async def invoke_delegate_tool(
        self, subagent_id: str | None, task: str, *, files: Sequence[str] | None = None,
        invocation_id: str, delegate: SubagentDelegate | None = None,
    ) -> dict[str, PydanticJsonValue]:
        try:
            result = await self.delegate_task(
                subagent_id,
                task,
                files=files,
                invocation_id=invocation_id,
                _delegate=delegate,
            )
            return result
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
                    if error.safe_details.get("reason") == "files_not_supported":
                        raise ToolCallRetry("files: This delegation does not accept files. Omit files and retry.") from error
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

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_tool_usage(self) -> ToolUsage | None:
        if not self._refs and self._default_ref is None:
            return None
        delegate = "Pass the exact subagent ID as `id`."
        if self._default_ref is not None:
            delegate += " Omit `id` to delegate using this Agent's configuration."
        description = "Delegate when another Agent is better suited to the task."
        if self._refs:
            description += "\n\n" + "\n".join(
                f"- `{ref.id}`: {self._subagent_description(ref.id)}" if ref.id in self._descriptions else f"- `{ref.id}`"
                for ref in sorted(self._refs, key=lambda ref: ref.id)
            )
        return ToolUsage(
            title="Available subagents",
            description=description,
            tools={
                "delegate_task": delegate,
                **({"list_subagents": "Find subagent IDs when you do not know the exact ID."} if self._refs else {}),
            },
        )

    async def list_subagents(self) -> "list[dict[str, str]]":
        return [
            {
                "id": ref.id,
                "description": self._subagent_description(ref.id),
            }
            for ref in self._refs
        ]

    def _subagent_description(self, subagent_id: str) -> str:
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
        files: Sequence[str] | None = None,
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
        if files is None:
            files = ()
        elif not self._allow_files:
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "files", "reason": "files_not_supported"},
            )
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
        delegate = self._delegate if _delegate is None else _delegate
        if delegate is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        result = await delegate(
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
        cls, error: AIError, *, subagent_id: str | None, recorded_data: bool = False,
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
        message = (f"{subject} {description}." if recorded_data else
                   f"{subject} {description} and produced no result.")
        if projected:
            message += " Details: " + json.dumps(projected, ensure_ascii=False, separators=(",", ":")) + "."
        message += (" Use only confirmed values in data. Null means unavailable, not empty. Do not claim completion."
                    if recorded_data else
                    " Do not infer findings or claim completion from this missing result. "
                    "If the task depends on this work, resolve or report the failure.")
        return message


__all__ = ["SUBAGENT_CAPABILITY_ID", "SubagentCapability", "SubagentDelegate"]
