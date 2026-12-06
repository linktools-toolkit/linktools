#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task invocation context and effect result contracts."""

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Generic, Literal, Protocol, TypeVar, overload

from ..core import (
    ImmutableJsonMapping,
    JsonValue,
    Principal,
    CorrelationData,
    TaskStatus,
    canonical_sha256,
    canonical_json_bytes,
    normalize_json_value,
    normalize_correlation,
)
from ..errors import AIError, ErrorCode, normalize_safe_error_details
from ._capture import TaskInvocationInputRef
from ._graph import TaskNodeResultRef, TaskResultRef, normalize_retry_delay_seconds, normalize_timeout_seconds

AppT = TypeVar("AppT")
_ResultT = TypeVar("_ResultT")
_TASK_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_RESULT_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True, weakref_slot=True)
class TaskBindingContract:
    """Durable semantic binding for one application-owned task handler."""

    id: str
    revision: int
    effect_policy: Literal["none", "replay_safe", "non_replay_safe"]
    output_contract: Mapping[str, JsonValue]
    timeout_seconds: float | None
    max_attempts: int
    retry_delay_seconds: float
    reconcile: bool = False
    version: int = 1

    def __post_init__(self) -> None:
        normalized_timeout = normalize_timeout_seconds(self.timeout_seconds)
        normalized_retry_delay = normalize_retry_delay_seconds(
            self.retry_delay_seconds
        )
        if (
            not isinstance(self.id, str)
            or _TASK_ID.fullmatch(self.id) is None
        ):
            raise ValueError("task binding id is invalid")
        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision < 1
            or self.effect_policy not in {"none", "replay_safe", "non_replay_safe"}
            or isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
            or not isinstance(self.reconcile, bool)
            or not isinstance(self.version, int)
            or isinstance(self.version, bool)
            or self.version != 1
        ):
            raise ValueError("task binding contract is invalid")
        normalized = normalize_json_value(dict(self.output_contract))
        if not isinstance(normalized, dict):
            raise ValueError("task output contract must be a JSON object")
        object.__setattr__(self, "output_contract", ImmutableJsonMapping(normalized))
        object.__setattr__(self, "timeout_seconds", normalized_timeout)
        object.__setattr__(self, "retry_delay_seconds", normalized_retry_delay)

    @property
    def binding_digest(self) -> str:
        return canonical_sha256(
            {
                "contract": "task-binding-v1",
                "id": self.id,
                "revision": self.revision,
                "effect_policy": self.effect_policy,
                "output_contract": dict(self.output_contract),
                "timeout_seconds": self.timeout_seconds,
                "max_attempts": self.max_attempts,
                "retry_delay_seconds": self.retry_delay_seconds,
                "reconcile": self.reconcile,
            }
        )


@dataclass(frozen=True, slots=True)
class TaskDependency:
    node_id: str
    result_digest: str
    execution_id: str
    input_capture: TaskInvocationInputRef | None = None
    capture_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("task dependency node id is required")
        if (
            not isinstance(self.result_digest, str)
            or _RESULT_DIGEST.fullmatch(self.result_digest) is None
        ):
            raise ValueError("task dependency result digest is invalid")
        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise ValueError("task dependency execution id is required")


@dataclass(frozen=True, slots=True)
class TaskDependencyState:
    """Terminal dependency semantics, with optional failed-attempt provenance.

    The execution ID identifies the exact unsuccessful attempt seen at
    admission. It grants no access to its execution or recorded data.
    Successful dependencies retain their separate result reference.
    """

    status: TaskStatus
    result_digest: "str | None" = None
    error_code: "str | None" = None
    error_digest: "str | None" = None
    execution_id: "str | None" = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.status not in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.BLOCKED,
            TaskStatus.CANCELLED,
        }:
            raise ValueError("task dependency state must be terminal")
        if self.execution_id is not None and (
            self.status not in {TaskStatus.FAILED, TaskStatus.CANCELLED}
            or not isinstance(self.execution_id, str)
            or not self.execution_id.strip()
        ):
            raise ValueError("dependency execution identity requires an unsuccessful execution")
        if self.status is TaskStatus.SUCCEEDED:
            if (
                not isinstance(self.result_digest, str)
                or _RESULT_DIGEST.fullmatch(self.result_digest) is None
                or self.error_code is not None
                or self.error_digest is not None
            ):
                raise ValueError("successful task dependency state is invalid")
            return
        if self.result_digest is not None:
            raise ValueError("failed task dependency state cannot carry a result")
        if self.error_code is not None and (
            not isinstance(self.error_code, str) or not self.error_code
        ):
            raise ValueError("task dependency error code is invalid")
        if self.error_digest is not None and (
            not isinstance(self.error_digest, str)
            or _RESULT_DIGEST.fullmatch(self.error_digest) is None
        ):
            raise ValueError("task dependency error digest is invalid")

    def to_payload(self) -> "dict[str, JsonValue]":
        value: dict[str, JsonValue] = {"status": self.status.value}
        if self.status is TaskStatus.SUCCEEDED:
            value["result_digest"] = self.result_digest
        else:
            value["error_code"] = self.error_code
            value["error_digest"] = self.error_digest
        return value


class TaskArtifactPublisher(Protocol):
    async def publish(
        self,
        name: str,
        chunks: AsyncIterator[bytes],
        *,
        mime_type: str,
        expected_size: int,
        expected_digest: str,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class TaskEffectResolution:
    """An observed external Task effect outcome.

    ``failed`` explicitly accepts a stopped Task's partial effects while
    recording failure. Only the admitted principal through the authorized graph control
    operation accepts it; automatic reconciliation leaves that decision recovery-required.
    ``safe_details`` must contain only safe diagnostic JSON, at most 8 KiB.
    """

    kind: str
    value: JsonValue | None = None
    error_code: ErrorCode | None = None
    safe_details: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in {"applied", "not_applied", "unknown", "failed"}:
            raise ValueError("task effect resolution kind is invalid")
        if self.kind != "applied" and self.value is not None:
            raise ValueError("only an applied effect can carry a value")
        object.__setattr__(self, "value", normalize_json_value(self.value))
        if self.kind == "failed":
            if not isinstance(self.error_code, ErrorCode):
                raise ValueError("a failed effect requires an error code")
        elif self.error_code is not None or self.safe_details:
            raise ValueError("only a failed effect can carry error details")
        details = normalize_safe_error_details(self.safe_details)
        if len(canonical_json_bytes(details)) > 8192:
            raise ValueError("task effect error details exceed 8192 bytes")
        object.__setattr__(self, "safe_details", ImmutableJsonMapping(details))


@dataclass(frozen=True, slots=True)
class TaskNodeContext(Generic[AppT]):
    app: AppT
    principal: Principal
    graph_id: str
    node_id: str
    execution_id: str
    input: Mapping[str, JsonValue]
    dependencies: Mapping[str, TaskDependency]
    idempotency_key: str
    _dependency_reader: Callable[[TaskDependency], Awaitable[JsonValue]] = field(
        repr=False,
        compare=False,
    )
    correlation: CorrelationData = field(default_factory=dict)
    artifacts: "TaskArtifactPublisher | None" = None
    dependency_states: "Mapping[str, TaskDependencyState]" = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.graph_id, str) or not self.graph_id.strip():
            raise ValueError("task graph id is required")
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("task node id is required")
        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise ValueError("task execution id is required")
        if (
            not isinstance(self.idempotency_key, str)
            or not self.idempotency_key.strip()
        ):
            raise ValueError("task idempotency key is required")
        if not isinstance(self.input, Mapping):
            raise TypeError("task node input must be a mapping")
        normalized_input = normalize_json_value(dict(self.input))
        if not isinstance(normalized_input, dict):
            raise TypeError("task node input must be a mapping")
        dependencies = dict(self.dependencies)
        if any(
            not isinstance(key, str)
            or not isinstance(value, TaskDependency)
            for key, value in dependencies.items()
        ):
            raise ValueError("task dependency mapping is invalid")
        object.__setattr__(self, "input", ImmutableJsonMapping(normalized_input))
        object.__setattr__(self, "dependencies", MappingProxyType(dependencies))
        dependency_states = dict(self.dependency_states)
        if any(
            not isinstance(key, str) or not isinstance(value, TaskDependencyState)
            for key, value in dependency_states.items()
        ):
            raise ValueError("task dependency states are invalid")
        object.__setattr__(
            self,
            "dependency_states",
            MappingProxyType(dependency_states),
        )
        object.__setattr__(self, "correlation", normalize_correlation(self.correlation))

    @overload
    async def read_dependency(self, name: TaskNodeResultRef[_ResultT]) -> _ResultT: ...

    @overload
    async def read_dependency(self, name: str) -> JsonValue: ...

    async def read_dependency(self, name: str | TaskNodeResultRef[object]) -> object:
        """Read one dependency body through its authorized Execution owner."""
        if isinstance(name, TaskNodeResultRef):
            name = name.node_id
        if not isinstance(name, str) or not name:
            raise KeyError(name)
        state = self.dependency_states.get(name)
        if state is not None and state.status is not TaskStatus.SUCCEEDED:
            raise AIError(ErrorCode.TASK_DEPENDENCY_FAILED)
        try:
            dependency = self.dependencies[name]
        except KeyError as error:
            raise KeyError(name) from error
        value = await self._dependency_reader(dependency)
        normalized = normalize_json_value(value)
        if canonical_sha256(normalized) != dependency.result_digest:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_read_dependency", "reason": "dependency_result_digest_mismatch"},
            )
        return normalized


__all__ = [
    "TaskBindingContract",
    "TaskDependency",
    "TaskDependencyState",
    "TaskArtifactPublisher",
    "TaskEffectResolution",
    "TaskNodeContext",
]
