#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Immutable compiled Agent semantics plus exact binding lookup."""

from collections.abc import Mapping
from types import MappingProxyType

from ..core import validate_agent_id
from ..errors import AIError, ErrorCode
from ..spec import AgentSpecCodec
from ._binding import AgentBinding
from ._compiled import CompiledAgent


class AgentCatalog:
    def __init__(self, roots: Mapping[str, CompiledAgent]) -> None:
        for agent_id, compiled_agent in roots.items():
            validate_agent_id(agent_id)
            if compiled_agent.spec.id != agent_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "agent_registration", "reason": "compiled_agent_id_mismatch"},
                )
        self._roots = MappingProxyType(dict(roots))
        self._bindings: dict[str, AgentBinding] = {}

    @property
    def root_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._roots))

    def root_agent(self, agent_id: str) -> CompiledAgent:
        validate_agent_id(agent_id)
        try:
            return self._roots[agent_id]
        except KeyError as error:
            raise AIError(
                ErrorCode.AGENT_BINDING_UNAVAILABLE,
                safe_details={"agent_id": agent_id},
            ) from error

    def observed_agent(self, agent_id: str) -> CompiledAgent | None:
        """Return the observed declaration, not a live source lookup."""
        validate_agent_id(agent_id)
        return self._roots.get(agent_id)

    def register_binding(self, binding: AgentBinding) -> AgentBinding:
        existing = self._bindings.get(binding.binding_digest)
        if existing is not None and _same_runtime_compiled_agent(
            existing.compiled_agent,
            binding.compiled_agent,
        ):
            return existing
        self._bindings[binding.binding_digest] = binding
        return binding

    def binding(self, binding_digest: str) -> AgentBinding:
        try:
            return self._bindings[binding_digest]
        except KeyError as error:
            raise AIError(
                ErrorCode.AGENT_BINDING_UNAVAILABLE,
                safe_details={"binding_digest": binding_digest},
            ) from error


def _same_compiled_agent(left: CompiledAgent, right: CompiledAgent) -> bool:
    return (
        AgentSpecCodec().to_contract_payload(left.spec)
        == AgentSpecCodec().to_contract_payload(right.spec)
        and tuple((item.kind, item.id, item.revision) for item in left.selected_tools) == tuple((item.kind, item.id, item.revision) for item in right.selected_tools)
        and tuple((item.kind, item.id, item.revision) for item in left.selected_skills) == tuple((item.kind, item.id, item.revision) for item in right.selected_skills)
        and tuple((item.kind, item.id, item.revision) for item in left.selected_mcp) == tuple((item.kind, item.id, item.revision) for item in right.selected_mcp)
        and tuple((item.kind, item.id, item.revision) for item in left.selected_capabilities) == tuple((item.kind, item.id, item.revision) for item in right.selected_capabilities)
        and left.selected_subagents == right.selected_subagents
        and left.tool_policy == right.tool_policy
        and left.mcp_policy == right.mcp_policy
    )


def _same_runtime_compiled_agent(
    left: CompiledAgent,
    right: CompiledAgent,
) -> bool:
    if (
        not _same_compiled_agent(left, right)
        or left.model is not right.model
        or left.spec.metadata != right.spec.metadata
    ):
        return False
    for left_values, right_values in (
        (left.selected_tools, right.selected_tools),
        (left.selected_skills, right.selected_skills),
        (left.selected_mcp, right.selected_mcp),
        (left.selected_capabilities, right.selected_capabilities),
        (left.runtime_contributions, right.runtime_contributions),
    ):
        if len(left_values) != len(right_values) or any(
            (left_value.kind, left_value.id, left_value.revision)
            != (right_value.kind, right_value.id, right_value.revision)
            or left_value.value is not right_value.value
            for left_value, right_value in zip(
                left_values,
                right_values,
                strict=True,
            )
        ):
            return False
    return True


__all__ = ["AgentCatalog"]
