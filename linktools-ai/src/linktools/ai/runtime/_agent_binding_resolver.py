#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resolve current Agent admissions and execution-owned hook and child contracts."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from ..agent import (
    AgentBinding,
    AgentBindingContract,
    AgentCatalog,
    AgentCompiler,
    AgentRecordRule,
    bind_recording,
    OutputBinding,
)
from ..model import ModelBinding
from ..errors import AIError, ErrorCode


if TYPE_CHECKING:
    from pydantic import BaseModel
    from ..persistence.contracts import ToolOperationRecord


_RecordingRules = Mapping[tuple[str, int], AgentRecordRule]
_BindingSource = tuple[AgentCompiler, _RecordingRules]


class _AgentBindingResolver:
    """Use one current declaration observation for an admission or restore."""

    def __init__(
        self,
        catalog: AgentCatalog,
        compiler: AgentCompiler,
        *,
        current_compiler: Callable[[], Awaitable[AgentCompiler]] | None = None,
        current_source: Callable[[], Awaitable[_BindingSource]] | None = None,
    ) -> None:
        if not isinstance(catalog, AgentCatalog):
            raise TypeError("catalog must be AgentCatalog")
        if not isinstance(compiler, AgentCompiler):
            raise TypeError("compiler must be AgentCompiler")
        self._catalog = catalog
        self._compiler = compiler
        if current_compiler is not None and not callable(current_compiler):
            raise TypeError("current_compiler must be callable or None")
        if current_source is not None and current_compiler is not None:
            raise TypeError("supply one current Agent binding source")
        self._current_compiler = current_compiler
        self._current_source = current_source

    @property
    def root_ids(self) -> tuple[str, ...]:
        return self._catalog.root_ids

    async def _source_for_resolution(self) -> _BindingSource:
        if self._current_source is not None:
            return await self._current_source()
        compiler = (
            self._compiler
            if self._current_compiler is None
            else await self._current_compiler()
        )
        if not isinstance(compiler, AgentCompiler):
            raise TypeError("current_compiler must return AgentCompiler")
        return compiler, {}

    async def resolve_agent(
        self,
        agent_id: str,
        derivations: Sequence[Mapping[str, object]] = (),
        output: "type[BaseModel] | OutputBinding | None" = None,
    ) -> AgentBinding:
        """Resolve one new admission from a single current source observation."""
        compiler, rules = await self._source_for_resolution()
        compiled = compiler.compile_registered(agent_id, derivations)
        binding = compiler.bind(compiled, output=output)
        return await self._resolve_binding(binding, compiler, rules)

    async def resolve(self, binding: AgentBinding) -> AgentBinding:
        """Resolve dependencies without reinterpreting an existing declaration."""
        if not isinstance(binding, AgentBinding):
            raise TypeError("binding must be AgentBinding")
        compiler, rules = await self._source_for_resolution()
        return await self._resolve_binding(binding, compiler, rules)

    async def _resolve_binding(
        self, binding: AgentBinding, compiler: AgentCompiler, rules: _RecordingRules,
    ) -> AgentBinding:
        contract = await self._resolve_contract(
            binding.binding_contract, compiler,
        )
        # Resolution adds dependency facts; it does not replace admitted metadata
        # or Python output validation with a decoded copy of its durable schema.
        recording = binding.recording
        if recording is None:
            recording = bind_recording(contract.agent_spec.record, rules)
        return binding if contract == binding.binding_contract and recording is binding.recording else replace(
            binding, binding_contract=contract, recording=recording,
        )

    async def restore(
        self, contract: AgentBindingContract, *, model: ModelBinding | None = None,
    ) -> AgentBinding:
        """Keep admitted Agent facts and hooks while resolving the current directory."""
        compiler, rules = await self._source_for_resolution()
        binding = compiler.restore(contract, model=model)
        return await self._resolve_binding(binding, compiler, rules)

    async def _restore_split_wait_binding(
        self, contract: AgentBindingContract, original: "ToolOperationRecord",
    ) -> AgentBinding:
        """Restore only a catalog selection proven by the original deferred call."""
        ref = original.capability_ref
        if (contract.binding_digest != original.binding_digest
                or ref is None or ref.kind != "tool"
                or tuple(contract.agent_spec.allow_tools) != (ref.id,)):
            # A wildcard/class/MCP selector or multiple candidates are not
            # immutable facts in AgentBindingContract. The leaf proves only itself.
            raise AIError(
                ErrorCode.AGENT_BINDING_UNAVAILABLE,
                safe_details={"phase": "agent_binding_restore", "reason": "bound_tool_selection_not_exact"},
            )
        binding = await self.restore(contract)
        compiled = binding.compiled_agent
        if (len(compiled.selected_tools) != 1 or compiled.selected_mcp or compiled.selected_skills
                or compiled.selected_subagents or compiled.selected_capabilities
                or (compiled.selected_tools[0].id, compiled.selected_tools[0].revision) != (ref.id, ref.revision)):
            raise AIError(
                ErrorCode.AGENT_BINDING_UNAVAILABLE,
                safe_details={"phase": "agent_binding_restore", "reason": "resolved_tool_selection_mismatch"},
            )
        return binding

    async def resolve_root(self, agent_id: str) -> AgentBindingContract:
        """Resolve one current Agent as a root execution target and its children."""
        return (await self.resolve_agent(agent_id)).binding_contract

    async def resolve_contract(
        self,
        binding_contract: AgentBindingContract,
    ) -> AgentBindingContract:
        """Resolve declared dependencies while retaining admitted contract facts."""
        compiler, _ = await self._source_for_resolution()
        return await self._resolve_contract(binding_contract, compiler)

    async def _resolve_contract(
        self,
        binding_contract: AgentBindingContract,
        compiler: AgentCompiler,
    ) -> AgentBindingContract:
        if not isinstance(binding_contract, AgentBindingContract):
            raise TypeError("binding_contract must be AgentBindingContract")
        if binding_contract.subagent_bindings:
            return binding_contract
        children = tuple(
            [await self._resolve_child(ref.id, ref.revision, compiler) for ref in binding_contract.subagents]
        )
        return replace(binding_contract, subagent_bindings=children)

    async def _resolve_child(
        self, agent_id: str, revision: int, compiler: AgentCompiler,
    ) -> AgentBindingContract:
        compiled = compiler.compile_registered(agent_id)
        if compiled.spec.revision != revision:
            raise AIError(ErrorCode.AGENT_BINDING_UNAVAILABLE, safe_details={"agent_id": agent_id})
        binding = compiler.bind_subagent(compiled)
        return binding.binding_contract


__all__ = ["_AgentBindingResolver"]
