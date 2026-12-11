#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vendor-neutral Subagent discovery and delegation capability."""

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from pydantic import JsonValue as PydanticJsonValue
from pydantic_ai.tools import RunContext as PydanticRunContext, Tool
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
_DELEGATION_RESULT_GUIDANCE = (
    "Read execution status and formal output separately from recorded data. "
    "Optional data contains confirmed fields, including after failure. "
    "Missing data means none was reported for this outcome. "
    "Null (for data or for a field) means unavailable, not empty."
)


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
        input: Mapping[str, JsonValue] | None = None,
    ) -> "dict[str, JsonValue]": ...


class SubagentCapability(BaseCapability[AgentContext[object]]):
    def __init__(
        self,
        refs: "Sequence[SubagentRef]" = (),
        delegate: SubagentDelegate | None = None,
        descriptions: "Mapping[str, str | None] | None" = None,
        *,
        allow_files: bool = False,
        input_schemas: Mapping[str, Mapping[str, JsonValue]] | None = None,
        _default_ref: SubagentRef | None = None,
        _wrap_toolset: Callable[
            ["SubagentCapability", FunctionToolset[AgentContext[object]]], AbstractToolset[AgentContext[object]],
        ] | None = None,
    ) -> None:
        self.id = "runtime.subagents" if delegate is None else SUBAGENT_CAPABILITY_ID
        if delegate is None and (refs or descriptions or input_schemas or _default_ref is not None or _wrap_toolset is not None):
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
        schemas = {} if input_schemas is None else dict(input_schemas)
        if not schemas.keys() <= self._by_id.keys():
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        self._typed = {
            self.dedicated_tool_name(ref.id): (ref, Draft202012Validator(dict(schemas[ref.id])))
            for ref in ordered if ref.id in schemas
        }
        self._generic = {ref.id: ref for ref in ordered if ref.id not in schemas}
        self._descriptions = metadata
        self._delegate = delegate
        if not isinstance(allow_files, bool):
            raise TypeError("allow_files must be bool")
        self._allow_files = allow_files
        self._default_ref = _default_ref if _default_ref is None or _default_ref.id not in schemas else None
        self._wrap_toolset = _wrap_toolset

    @property
    def is_runtime_declaration(self) -> bool:
        """Whether this capability provides host configuration rather than its own delegate."""
        return self._delegate is None

    def for_runtime(
        self, refs: Sequence[SubagentRef], delegate: SubagentDelegate, *,
        descriptions: Mapping[str, str | None], default_ref: SubagentRef | None,
        input_schemas: Mapping[str, Mapping[str, JsonValue]] | None = None,
        wrap_toolset: Callable[
            ["SubagentCapability", FunctionToolset[AgentContext[object]]], AbstractToolset[AgentContext[object]],
        ] | None,
    ) -> "SubagentCapability":
        """Attach Runtime's admitted subagents and dispatcher without mutating the declaration."""
        if not self.is_runtime_declaration:
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        return SubagentCapability(
            refs, delegate, descriptions, allow_files=self._allow_files,
            input_schemas=input_schemas, _default_ref=default_ref, _wrap_toolset=wrap_toolset,
        )

    @classmethod
    def dedicated_tool_name(cls, subagent_id: str) -> str:
        """Return the exact portable tool name for a structured subagent."""
        name = f"delegate_task__{subagent_id}"
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None:
            raise AIError(
                ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                safe_details={"reason": "subagent_id_not_portable_tool_name", "subagent_id": subagent_id},
            )
        return name

    @property
    def delegation_tool_names(self) -> tuple[str, ...]:
        """Names of all delegation entry points; discovery is not delegation."""
        generic = ("delegate_task",) if self._generic or self._default_ref is not None else ()
        return (*generic, *self._typed)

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
            """List available subagents and the tool to call for each."""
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
            _DELEGATION_RESULT_GUIDANCE,
            "",
            "Args:",
            f"    id: {id_description}",
            "    task: Goal, constraints, findings, and deliverable. Include references instead of pasting file contents.",
        ]
        if self._allow_files:
            doc.append("    files: Workspace-relative paths of files to transfer, not references. Omit if none.")
        tool.__doc__ = "\n".join(doc)
        if "delegate_task" in self.delegation_tool_names:
            toolset.add_function(
                tool, name="delegate_task", metadata=tool_metadata(compaction_keep_result=True, base=_registered_preview("id")),
            )
        for name, (ref, validator) in self._typed.items():
            toolset.add_tool(self._dedicated_tool(name, ref, validator.schema))

        return toolset if self._wrap_toolset is None else self._wrap_toolset(self, toolset)

    def _dedicated_tool(
        self, name: str, ref: SubagentRef, schema: Mapping[str, JsonValue],
    ) -> Tool[AgentContext[object]]:
        properties = {
            "task": {"type": "string", "description": "Goal, constraints, and deliverable."},
            **schema.get("properties", {}),
        }
        if self._allow_files:
            properties["files"] = {
                "type": "array", "items": {"type": "string"},
                "description": "Workspace-relative paths of files to transfer. Omit if none.",
            }
        parameters = {
            "type": "object", "additionalProperties": False, "properties": properties,
            "required": ["task", *schema.get("required", [])],
        }
        if "$defs" in schema:
            parameters["$defs"] = schema["$defs"]

        async def call(ctx: PydanticRunContext[AgentContext[object]], /, **arguments: JsonValue) -> dict[str, JsonValue]:
            if not ctx.tool_call_id:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "subagent_invocation", "reason": "tool_call_id_missing",
                })
            return await self.invoke_named_tool(name, arguments, invocation_id=ctx.tool_call_id)

        description = f"{self._subagent_description(ref.id)}\n\n{_DELEGATION_RESULT_GUIDANCE}"
        tool = Tool.from_schema(call, name, description, parameters, takes_ctx=True)
        tool.metadata = tool_metadata(compaction_keep_result=True)
        return tool

    async def invoke_named_tool(
        self, tool_name: str, arguments: Mapping[str, JsonValue], *,
        invocation_id: str, delegate: SubagentDelegate | None = None,
    ) -> dict[str, JsonValue]:
        """Dispatch an admitted tool name using only its registered target and arguments."""
        if tool_name == "delegate_task":
            return await self.invoke_delegate_tool(
                arguments.get("id"), arguments.get("task"), files=arguments.get("files"),
                invocation_id=invocation_id, delegate=delegate,
            )
        target = self._typed.get(tool_name)
        if target is None:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
        ref, validator = target
        values = dict(arguments)
        task = values.pop("task", None)
        if "id" in values or not self._allow_files and "files" in values:
            raise ToolCallRetry("arguments: Remove fields that are not declared in the tool schema.")
        if self._allow_files and "files" in values and values["files"] is None:
            raise ToolCallRetry("files: Provide a list of workspace file paths or omit files.")
        files = values.pop("files", None)
        if error := next(validator.iter_errors(values), None):
            raise ToolCallRetry(self._input_validation_feedback(error))
        return await self._invoke_tool(
            self._dispatch(ref, task, files=files, invocation_id=invocation_id, delegate=delegate, input=values),
            subagent_id=ref.id,
        )

    @classmethod
    def _input_validation_feedback(cls, error: ValidationError) -> str:
        schema_path = iter(error.absolute_schema_path)
        fields = []
        for part in schema_path:
            if part == "properties":
                fields.append(next(schema_path))
            elif part in {"patternProperties", "dependentSchemas"}:
                next(schema_path)
        declared = iter(fields)
        name = next(declared, None)
        path = ""
        for part in error.absolute_path:
            if type(part) is int:
                path += f"[{part}]"
            elif part == name:
                path += f".{name}" if path else name
                name = next(declared, None)
            else:
                # A dynamic object key is model-provided, not a schema field.
                path += "[key]"
        if error.validator == "required":
            field = next((key for key in error.validator_value if key not in error.instance), None)
            if field:
                path += f".{field}" if path else field
            correction = "Provide the required field from the tool schema."
        elif error.validator == "additionalProperties":
            correction = "Remove fields that are not declared in the tool schema."
        elif error.validator == "type":
            types = error.validator_value
            expected = types if isinstance(types, str) else " or ".join(types)
            correction = f"Provide a value of type {expected}."
        else:
            correction = "Supply a value that satisfies the tool schema."
        return f"{path or 'arguments'}: {correction}"

    async def invoke_delegate_tool(
        self, subagent_id: str | None, task: str, *, files: Sequence[str] | None = None,
        invocation_id: str, delegate: SubagentDelegate | None = None,
    ) -> dict[str, PydanticJsonValue]:
        return await self._invoke_tool(
            self.delegate_task(subagent_id, task, files=files, invocation_id=invocation_id, _delegate=delegate),
            subagent_id=subagent_id,
        )

    async def _invoke_tool(
        self, call: Awaitable[dict[str, JsonValue]], *, subagent_id: str | None,
    ) -> dict[str, PydanticJsonValue]:
        try:
            return await call
        except _DelegatedTaskPromptError as error:
            raise ToolCallRetry(
                "The delegated task exceeds the allowed prompt size. Shorten the "
                "task and retry."
            ) from error
        except AIError as error:
            if error.code is ErrorCode.TOOL_EXECUTION_FAILED:
                raise ToolCallFailed(self.format_failure(error, subagent_id=subagent_id)) from error
            if error.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID:
                dedicated = error.safe_details.get("tool")
                if isinstance(dedicated, str):
                    raise ToolCallRetry(f"id: Call `{dedicated}` directly for this subagent.") from error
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
        tools = {}
        if "delegate_task" in self.delegation_tool_names:
            notes = []
            if self._default_ref is not None:
                notes.append("Omit `id` to delegate using this Agent's configuration.")
            if self._generic:
                notes.append("Pass one of these exact IDs as `id`:")
                notes.extend(
                    f"  - `{ref.id}`: {self._subagent_description(ref.id)}"
                    if ref.id in self._descriptions else f"  - `{ref.id}`"
                    for ref in self._generic.values()
                )
            tools["delegate_task"] = "\n".join(notes)
        tools.update({
            name: f"Call directly: {self._subagent_description(ref.id)}"
            for name, (ref, _) in self._typed.items()
        })
        if self._refs:
            discovery = "List subagent IDs and descriptions."
            if self._typed:
                discovery += " Call the returned `tool` directly when present."
            if self._generic:
                discovery += " For entries without `tool`, pass the exact `id` to `delegate_task`."
            tools["list_subagents"] = discovery
        return ToolUsage(
            title="Available subagents",
            order=-10,
            description="Delegate when another Agent is better suited to the task.",
            tools=tools,
        )

    async def list_subagents(self) -> "list[dict[str, str]]":
        typed_names = {ref.id: name for name, (ref, _) in self._typed.items()}
        return [
            {
                "id": ref.id,
                "description": self._subagent_description(ref.id),
                **({"tool": typed_names[ref.id]} if ref.id in typed_names else {}),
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
        ref = self._default_ref if subagent_id is None else self._generic.get(subagent_id)
        if ref is None:
            details = {"subagent_id": subagent_id}
            if subagent_id in self._by_id:
                details["tool"] = self.dedicated_tool_name(subagent_id)
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details=details)
        return await self._dispatch(ref, task, files=files, invocation_id=invocation_id, delegate=_delegate)

    async def _dispatch(
        self, ref: SubagentRef, task: JsonValue, *, files: Sequence[str] | JsonValue | None,
        invocation_id: str, delegate: SubagentDelegate | None = None,
        input: Mapping[str, JsonValue] | None = None,
    ) -> dict[str, JsonValue]:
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
        delegate = self._delegate if delegate is None else delegate
        if delegate is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if input is None:
            result = await delegate(ref, task.strip(), files=paths, invocation_id=invocation_id)
        else:
            result = await delegate(ref, task.strip(), files=paths, invocation_id=invocation_id, input=input)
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
