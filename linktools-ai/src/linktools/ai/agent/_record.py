#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host rules for recording confirmed tool results in an Agent execution."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from jsonschema import Draft202012Validator

from ..core import ExecutionStatus, JsonValue, canonical_json_bytes, normalize_json_value
from ..errors import AIError, ErrorCode
from ..spec import AgentRecordRef, canonicalize_json_schema


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentRecordRule:
    """One revisioned, host-owned rule for a field of recorded data."""

    id: str
    schema: Mapping[str, JsonValue]
    initial: JsonValue
    on_committed: Mapping[str, Callable[[JsonValue, JsonValue], JsonValue]]
    revision: int = 1
    _validator: Draft202012Validator = field(init=False, repr=False, compare=False)
    _initial_bytes: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        AgentRecordRef(self.id, revision=self.revision)
        schema = canonicalize_json_schema(self.schema)
        initial_bytes = canonical_json_bytes(self.initial)
        initial = json.loads(initial_bytes)
        validator = Draft202012Validator(schema)
        if initial is None or not validator.is_valid(initial):
            raise ValueError("record initial value must be non-null and match its schema")
        handlers = dict(self.on_committed)
        if any(not tool or not callable(handler) for tool, handler in handlers.items()):
            raise ValueError("record handlers require registered tool names and callable updates")
        object.__setattr__(self, "on_committed", MappingProxyType(handlers))
        object.__setattr__(self, "_validator", validator)
        object.__setattr__(self, "_initial_bytes", initial_bytes)

    def initial_value(self) -> JsonValue:
        return json.loads(self._initial_bytes)

    def update(self, tool_id: str, current: JsonValue, result: JsonValue) -> JsonValue:
        updated = self.on_committed[tool_id](current, result)
        candidate = json.loads(canonical_json_bytes(updated))
        if candidate is None or not self._validator.is_valid(candidate):
            raise ValueError("record update must be non-null and match its schema")
        return candidate


@dataclass(frozen=True, slots=True)
class AgentRecording:
    """The exact rule instances and result filtering selected by one Agent."""

    slots: Mapping[str, tuple[AgentRecordRef, AgentRecordRule]]

    def initial(self) -> dict[str, JsonValue]:
        return {field: rule.initial_value() for field, (_, rule) in self.slots.items()}

    def matches(self, tool_id: str) -> bool:
        return any(tool_id in rule.on_committed for _, rule in self.slots.values())

    def prepare_update(
        self, tool_id: str, result: object,
    ) -> Callable[[Mapping[str, JsonValue] | None], Mapping[str, JsonValue]]:
        try:
            result_bytes = canonical_json_bytes(normalize_json_value(result))
        except (TypeError, ValueError):
            result_bytes = None

        def update(current: Mapping[str, JsonValue] | None) -> Mapping[str, JsonValue]:
            current = self.initial() if current is None else current
            next_values = dict(current)
            for field, (_, rule) in self.slots.items():
                if tool_id not in rule.on_committed:
                    continue
                previous = current[field]
                if previous is None:
                    continue
                if result_bytes is None:
                    next_values[field] = None
                    continue
                try:
                    next_values[field] = rule.update(
                        tool_id,
                        json.loads(canonical_json_bytes(previous)),
                        json.loads(result_bytes),
                    )
                except Exception:
                    # A broken optional handler must not hide or repeat a committed effect.
                    next_values[field] = None
            return next_values

        return update

    def receipt(
        self, outcome: ExecutionStatus, values: Mapping[str, JsonValue] | None,
    ) -> dict[str, JsonValue]:
        fields = [field for field, (ref, _) in self.slots.items() if outcome.value.lower() in ref.return_on]
        if not fields:
            return {}
        return {"data": None if values is None else {field: values[field] for field in fields}}


def bind_recording(
    references: Mapping[str, AgentRecordRef],
    rules: Mapping[tuple[str, int], AgentRecordRule],
) -> AgentRecording | None:
    if not references:
        return None
    slots: dict[str, tuple[AgentRecordRef, AgentRecordRule]] = {}
    for field, ref in references.items():
        rule = rules.get((ref.id, ref.revision))
        if rule is None:
            raise AIError(
                ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                "Agent record rule is not registered",
                safe_details={"field": f"record.{field}", "id": ref.id, "revision": ref.revision},
            )
        slots[field] = ref, rule
    return AgentRecording(MappingProxyType(slots))


__all__ = ["AgentRecording", "AgentRecordRule", "bind_recording"]
