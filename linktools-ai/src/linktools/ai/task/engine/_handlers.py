#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interpret registered task handlers and their declaration contracts."""

from collections.abc import Mapping
from typing import TypeVar, cast

from pydantic import BaseModel

from ...agent import OutputBinding, bind_output, restore_output
from ...core import JsonValue, normalize_json_value
from ...errors import AIError, ErrorCode
from ...task import Task, TaskNode, TaskNodeContext, TaskRef
from ._agent import AgentTaskRunner

AppT = TypeVar("AppT")


class TaskCallableAdapter:
    def __init__(self, task: Task[AppT]) -> None:
        if task.function is None:
            raise TypeError("runner-backed Task cannot use function adapter")
        self._task = task

    @property
    def effect_policy(self) -> str:
        return self._task.effect_policy

    @property
    def output_type(self) -> type[BaseModel] | None:
        return self._task.output_type

    @property
    def reconcile(self) -> object:
        return self._task.reconcile_callback

    def normalize(self, input: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        return self._task.normalize(input)

    async def run(self, context: TaskNodeContext[AppT]) -> JsonValue:
        function = self._task.function
        if function is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_run", "reason": "task_handler_missing"},
            )
        return await function(context)

    async def cancel(self, context: TaskNodeContext[AppT]) -> None:
        callback = self._task.cancel_callback
        if callback is not None:
            await callback(context)


class TaskRunnerAdapter:
    def __init__(self, task: Task[AppT]) -> None:
        runner = task.runner
        if runner is None:
            raise TypeError("function-backed Task cannot use runner adapter")
        self.task = task
        self.runner = runner
        self.effect_policy = task.effect_policy
        self.output_type = task.output_type
        self.reconcile = task.contract["reconcile"]

    def normalize(self, input: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        if isinstance(self.runner, AgentTaskRunner):
            return self.runner.normalize(input)
        return self.task.normalize(input)

    def normalize_durable(
        self,
        input: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]:
        if isinstance(self.runner, AgentTaskRunner):
            return self.runner.normalize_durable(input)
        return self.normalize(input)


class DeferredInputHandler:
    _ref = TaskRef.deferred_input()
    id = _ref.id
    revision = _ref.revision
    effect_policy = "none"
    output_type = None
    reconcile = None

    def normalize(self, input: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        return normalize_json_value(dict(input))

    async def run(self, context: TaskNodeContext[AppT]) -> JsonValue:
        del context
        raise AIError(ErrorCode.TASK_NOT_READY)

    async def cancel(self, context: TaskNodeContext[AppT]) -> None:
        del context


def normalize_handler_body(value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise TypeError("task handler normalize must return a mapping")
    normalized = normalize_json_value(_copy_json_mappings(value))
    if not isinstance(normalized, dict):
        raise TypeError("task handler normalize must return a mapping")
    return normalized


def _copy_json_mappings(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _copy_json_mappings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_json_mappings(item) for item in value]
    return value


def validate_task_output(node: TaskNode, output: JsonValue) -> None:
    if node.output_contract is not None:
        restore_output_contract(node.output_contract).validate_payload(output)


def handler_effect_policy(handler: object, *, request: bool) -> str:
    value = getattr(handler, "effect_policy", None)
    if value not in {"none", "replay_safe", "non_replay_safe"}:
        raise AIError(
            ErrorCode.REQUEST_FIELD_INVALID
            if request
            else ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details=None if request else {"phase": "graph_handler_effect_policy", "reason": "handler_effect_policy_invalid"},
        )
    return value


def resolve_output_contract(
    handler: object,
    output_type: object | None,
) -> dict[str, JsonValue] | None:
    if isinstance(handler, TaskRunnerAdapter):
        declared = handler.task.contract.get("output_contract")
        if isinstance(declared, Mapping) and declared.get("kind") == "schema":
            schema = declared.get("schema")
            if not isinstance(schema, Mapping):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            contract: dict[str, JsonValue] = {
                "mode": "structured",
                "schema": dict(schema),
            }
            restore_output_contract(contract)
            if (
                output_type is not None
                and resolve_output_contract(None, output_type) != contract
            ):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            return contract
    handler_output_type = getattr(handler, "output_type", None)
    output = output_type if handler_output_type is None else handler_output_type
    if output is None:
        return None
    binding = bind_output(cast("type[BaseModel]", output))
    return {
        "mode": binding.mode,
        "schema": binding.schema_definition,
    }


def handler_has_reconcile(handler: object) -> bool:
    if isinstance(handler, TaskRunnerAdapter):
        return handler.task.contract["reconcile"] is True
    return getattr(handler, "reconcile", None) is not None


def restore_output_contract(
    contract: Mapping[str, JsonValue],
) -> OutputBinding:
    try:
        return restore_output(contract["mode"], contract["schema"])
    except (KeyError, TypeError, ValueError) as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error


__all__ = [
    "TaskCallableAdapter",
    "TaskRunnerAdapter",
    "DeferredInputHandler",
    "normalize_handler_body",
    "validate_task_output",
    "handler_effect_policy",
    "resolve_output_contract",
    "handler_has_reconcile",
    "restore_output_contract",
]
