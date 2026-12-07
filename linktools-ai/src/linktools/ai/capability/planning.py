#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Planning tools borrowing the host-owned plan store."""

from collections.abc import Callable
from dataclasses import replace
from typing import cast, get_args

from pydantic_ai.capabilities import RawToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.tools import RunContext as PydanticRunContext, ToolDefinition
from pydantic_core import from_json
from pydantic_ai_harness.planning import (
    PlanItem as HarnessPlanItem,
    Planning,
    PlanStore,
    TaskStatus,
)

from ..core.planning import PlanStatus
from ._planning_store import PlanningStore
from ._tool_signal import ToolCallRetry
from ._tool_metadata import tool_metadata

_PLANNING_CAPABILITY_ID = "linktools.ai.planning"
_PLANNING_TOOL_NAME = "write_plan"
_INVALID_PLAN = "The plan content is invalid. Correct the plan and retry."
_PLAN_STATUSES = get_args(PlanStatus)
_PLAN_ITEM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "content": {"type": "string", "description": "Describe one step in imperative form."},
        "status": {
            "type": "string",
            "enum": list(_PLAN_STATUSES),
            "default": TaskStatus.pending.value,
            "description": "Current status of this step.",
        },
    },
    "required": ["content"],
}


def _validate_model_plan(ctx: PydanticRunContext[None], items: object) -> None:
    """Reject unsupported plans before the native tool accesses its run store."""
    del ctx
    if not isinstance(items, list):
        raise ToolCallRetry(_INVALID_PLAN)
    for index, item in enumerate(items):
        if not isinstance(item, HarnessPlanItem):
            raise ToolCallRetry(_INVALID_PLAN)
        path = f"items[{index}]"
        if item.status not in _PLAN_STATUSES:
            raise ToolCallRetry(
                f"{path}.status: blocked is not supported. Use pending, in_progress, completed, or cancelled."
            )
        if not isinstance(item.content, str) or not item.content.strip():
            raise ToolCallRetry(f"{path}.content: content must not be blank. Describe this step.")


class HarnessPlanning(Planning[None]):
    """Expose only the Runtime-supported Planning tool with its semantics."""

    @classmethod
    def for_store_resolver(cls, store_resolver: Callable[[PydanticRunContext[None]], PlanStore]) -> "HarnessPlanning":
        """Build the supported tool surface with a resolver for the execution's plan store."""
        return cls(
            id=_PLANNING_CAPABILITY_ID,
            tools=(_PLANNING_TOOL_NAME,),
            descriptions={_PLANNING_TOOL_NAME: "Replace the whole flat plan. If any step is invalid, nothing changes."},
            store_resolver=store_resolver,
        )

    async def before_tool_validate(
        self, ctx: PydanticRunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs,
    ) -> RawToolArgs:
        if tool_def.name != _PLANNING_TOOL_NAME:
            return args
        # Harness fills default fields and drops unknown keys during parsing.
        try:
            fields = from_json(args) if isinstance(args, str) else args
        except ValueError:
            return args
        if not isinstance(fields, dict):
            return args
        items = fields.get("items")
        if isinstance(items, list):
            for index, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                unsupported = item.keys() - _PLAN_ITEM_SCHEMA["properties"].keys()
                if not unsupported:
                    continue
                path = f"items[{index}]"
                if "id" in unsupported:
                    raise ToolCallRetry(f"{path}.id: IDs are host-generated. Omit id.")
                for name in ("active_form", "parent_id", "depends_on"):
                    if name in unsupported:
                        raise ToolCallRetry(f"{path}.{name}: This field is not supported. Omit {name}.")
                raise ToolCallRetry(f"{path}: Contains an unsupported field. Keep only content and status.")
        return fields

    def get_toolset(self) -> AbstractToolset[None] | None:
        toolset = super().get_toolset()
        if toolset is not None:
            tool = toolset.tools[_PLANNING_TOOL_NAME]
            tool.function_schema = replace(
                tool.function_schema,
                json_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "items": {
                            "type": "array",
                            "description": "The complete ordered list of plan steps.",
                            "items": _PLAN_ITEM_SCHEMA,
                        },
                    },
                    "required": ["items"],
                },
            )
            tool.args_validator = _validate_model_plan
            tool.metadata = tool_metadata(
                base=tool.metadata,
                plan_safe=True,
                compaction_keep_result=True,
            )
            return cast(AbstractToolset[None], toolset)
        return None


__all__ = ["HarnessPlanning", "PlanningStore"]
