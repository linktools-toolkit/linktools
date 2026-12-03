#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resolve current host capability declarations without owning their resources."""

from collections.abc import Iterator, Sequence
from copy import copy
from dataclasses import dataclass

from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai_harness.step_persistence import StepPersistence

from ..capability import (
    AgentContext, AssetCapability, CapabilityContribution,
    MemoryCapability, SessionCapability,
    ToolResponseFixture, ToolResponsesCapability, TraceCapability,
)
from ..core import CommitPolicy
from ..errors import AIError, ErrorCode
from ..persistence.capabilities import CapabilityPersistence
from ._step_capability import _StepPersistenceCapability
from ._capabilities import runtime_feature_leaves
from ._persistence_configuration import validate_persistence_capabilities, capability_persistence_ids


@dataclass(frozen=True, slots=True)
class _RuntimeFeaturePolicy:
    capabilities: tuple[AbstractCapability[AgentContext[object]], ...]
    session: SessionCapability
    memory_scope: str | None
    tool_responses: ToolResponseFixture | None
    capability_revisions: dict[str, int]
    capability_ids: tuple[str, ...]

    @property
    def restart_checkpoints(self) -> bool:
        return any(isinstance(leaf, (StepPersistence, _StepPersistenceCapability))
                   for item in self.capabilities for leaf in runtime_feature_leaves(item))

    def _traces(self) -> Iterator[TraceCapability[object]]:
        return (leaf for item in self.capabilities for leaf in runtime_feature_leaves(item)
                if isinstance(leaf, TraceCapability))

    @property
    def durable_trace(self) -> bool:
        return next(self._traces(), None) is not None

    @property
    def trace_commit(self) -> CommitPolicy | None:
        return next((trace.commit for trace in self._traces()), None)

    @property
    def supports_shared_trace_commit(self) -> bool:
        return all(trace.commit.mode != "terminal"
                   and trace.commit.buffer is None
                   and not trace.record_http_bodies for trace in self._traces())

    def for_native_session(self, *, stage_trace: bool) -> tuple[AbstractCapability[AgentContext[object]], ...]:
        def select(capability: AbstractCapability[AgentContext[object]]) -> AbstractCapability[AgentContext[object]] | None:
            # A native Session checkpoints in its own store. Do not bind the
            # independent Execution's persistent capability-write authority.
            if isinstance(capability, (StepPersistence, _StepPersistenceCapability, CapabilityPersistence)):
                return None
            if isinstance(capability, TraceCapability) and not stage_trace:
                return None
            if isinstance(capability, WrapperCapability):
                wrapped = capability.wrapped.visit_and_replace(select)
                if wrapped is None:
                    return None
                if wrapped is not capability.wrapped:
                    rebound = copy(capability)
                    rebound.wrapped = wrapped
                    return rebound
            return capability

        return tuple(
            selected for template in self.capabilities
            if (selected := template.visit_and_replace(select)) is not None
        )


def _runtime_feature_policy(
    candidates: Sequence[CapabilityContribution[object]],
) -> _RuntimeFeaturePolicy:
    session_capability = SessionCapability()
    session_declared = False
    memory_scope: str | None = None
    tool_responses: ToolResponseFixture | None = None
    def require_runtime_feature_scope(capability: AbstractCapability[object]) -> None:
        if isinstance(capability, CapabilityPersistence):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, "Persistent capabilities require runtime scope")
        if isinstance(capability, (
            StepPersistence,
            TraceCapability,
            ToolResponsesCapability,
            SessionCapability,
            MemoryCapability,
        )):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, "Runtime feature capabilities require Runtime scope")

    for candidate in candidates:
        if candidate.kind == "capability" and candidate.scope != "runtime":
            for leaf in runtime_feature_leaves(candidate.value):
                require_runtime_feature_scope(leaf)
    declared_ids: set[str] = set()
    for candidate in candidates:
        if candidate.scope != "runtime":
            continue
        for leaf in runtime_feature_leaves(candidate.value):
            if leaf.id is None:
                continue
            if leaf.id in declared_ids:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            declared_ids.add(leaf.id)

    def consume_runtime_declaration(capability: AbstractCapability[AgentContext[object]]) -> AbstractCapability[AgentContext[object]] | None:
        nonlocal tool_responses, session_capability, session_declared, memory_scope
        if isinstance(capability, MemoryCapability):
            if memory_scope is not None:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            memory_scope = capability.scope
            return None
        if isinstance(capability, SessionCapability):
            if session_declared:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            session_capability, session_declared = capability, True
            return None
        if isinstance(capability, ToolResponsesCapability):
            if tool_responses is not None:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            if not isinstance(capability.fixture, ToolResponseFixture):
                raise TypeError("fixture must be ToolResponseFixture")
            tool_responses = capability.fixture
            return None
        if isinstance(capability, AssetCapability):
            return None
        if isinstance(capability, WrapperCapability):
            wrapped = capability.wrapped.visit_and_replace(consume_runtime_declaration)
            if wrapped is None:
                return None
            rebound = copy(capability)
            rebound.wrapped = wrapped
            return rebound
        return capability

    capability_revisions: dict[str, int] = {}
    captured_capabilities: list[AbstractCapability[AgentContext[object]]] = []
    runtime_capability_values = []
    for candidate in candidates:
        if candidate.scope != "runtime":
            continue

        def capture_persistence(capability: AbstractCapability[AgentContext[object]]) -> AbstractCapability[AgentContext[object]] | None:
            if isinstance(capability, WrapperCapability):
                wrapped = capability.wrapped.visit_and_replace(capture_persistence)
                if wrapped is None:
                    return None
                rebound = copy(capability)
                rebound.wrapped = wrapped
                return rebound
            selected = consume_runtime_declaration(capability)
            if selected is not None:
                captured_capabilities.append(selected)
            if selected is None or not isinstance(selected, CapabilityPersistence):
                return selected
            identity = selected.id
            if identity is None:
                if capability is not candidate.value:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, "Persistent capability leaves require a registered identity")
                identity = candidate.id
            identity, = capability_persistence_ids(((identity, selected),))
            if identity in capability_revisions:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            capability_revisions[identity] = candidate.revision
            bound = copy(selected)
            bound.id = identity
            return bound

        selected = candidate.value.visit_and_replace(capture_persistence)
        if selected is not None:
            runtime_capability_values.append(selected)
    runtime_capabilities = tuple(runtime_capability_values)
    runtime_ids: set[str] = set()

    def register_runtime_id(capability: AbstractCapability[AgentContext[object]]) -> None:
        if capability.id is not None:
            if capability.id in runtime_ids:
                raise AIError(ErrorCode.CAPABILITY_CONFLICT)
            runtime_ids.add(capability.id)

    for capability in runtime_capabilities:
        capability.apply(register_runtime_id)
    validate_persistence_capabilities(captured_capabilities)
    return _RuntimeFeaturePolicy(
        runtime_capabilities, session_capability,
        memory_scope, tool_responses, capability_revisions, tuple(capability_revisions),
    )
