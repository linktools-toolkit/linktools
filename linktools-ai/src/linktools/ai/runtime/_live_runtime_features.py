#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resolve live feature declarations and prepare their Runtime-owned resources."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Generic, TypeVar

from pydantic_ai_harness.step_persistence import StepPersistence

from ..agent import AgentCompiler, CompiledAgent
from ..capability import AssetCapability, CapabilityContribution
from ..errors import AIError, ErrorCode
from ..spec import AgentSpec, RepositoryInstructions
from ._capabilities import runtime_feature_leaves
from ._feature_policy import _RuntimeFeaturePolicy, _runtime_feature_policy
from ._step_capability import _StepPersistenceCapability

if TYPE_CHECKING:
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.workspaces import WorkspaceBackend
    from ..agent import AgentRecordRule
    from ..asset import AssetStoreReader
    from ..capability import AgentContext
    from ..core import CommitPolicy
    from ..persistence import Persistence, SqlStepStore
    from ..persistence.runs import RuntimeAgentRunStore
    from ..workspace import Workspace
    from ._factory import _AgentLifecycle
    from ._features import RuntimeFeaturesResolution, RuntimeFeaturesSource

AppT = TypeVar("AppT")


def _resolution_asset_readers(resolution: "RuntimeFeaturesResolution | None") -> "dict[str, AssetStoreReader]":
    if resolution is None:
        return {}
    return {
        resolution.group_id: leaf.reader
        for contribution in resolution.contributions if contribution.kind == "capability"
        for leaf in runtime_feature_leaves(contribution.value) if isinstance(leaf, AssetCapability)
    }


def _validate_candidate_uniqueness(
    candidates: Sequence[CapabilityContribution[object]],
) -> None:
    identities = tuple((candidate.kind, candidate.id) for candidate in candidates)
    if len(identities) != len(set(identities)):
        raise AIError(ErrorCode.CAPABILITY_CONFLICT)


def _runtime_candidates(
    resolution: "RuntimeFeaturesResolution[AppT] | None",
    step_contribution: CapabilityContribution[AppT] | None,
) -> tuple[CapabilityContribution[AppT], ...]:
    candidates = () if resolution is None else resolution.contributions
    return candidates if step_contribution is None else (*candidates, step_contribution)


class _LiveRuntimeFeatures(Generic[AppT]):
    def __init__(
        self, source: "RuntimeFeaturesSource[AppT] | None", *,
        step_contribution: CapabilityContribution[AppT] | None,
        persistence: "Persistence", lifecycle: "_AgentLifecycle",
        workspace: "Workspace | None",
        workspace_factory: "Callable[..., WorkspaceBackend] | None",
        asset_sources: "Mapping[str, AssetStoreReader]",
        execution_commit: "CommitPolicy",
    ) -> None:
        self.source = source
        self._step_contribution = step_contribution
        self._persistence = persistence
        self._lifecycle = lifecycle
        self.workspace = workspace
        self.workspace_factory = workspace_factory
        self.asset_sources = asset_sources
        self.execution_commit = execution_commit
        self.run_store: "RuntimeAgentRunStore | None" = None
        self._default_step_store: "SqlStepStore | None" = None
        self._resource_lock = asyncio.Lock()

    def build_compiler(self, resolution: "RuntimeFeaturesResolution[AppT] | None") -> AgentCompiler:
        current = _runtime_candidates(resolution, self._step_contribution)
        _validate_candidate_uniqueness(current)
        agents = {item.id: item.value for item in current if item.kind == "agent"}
        models = {} if resolution is None else resolution.models
        if "default" not in agents and "default" in models:
            agents["default"] = AgentSpec("default")
        return AgentCompiler(
            candidates=tuple(item for item in current if item.kind != "agent"),
            defaults=None if resolution is None else resolution.defaults,
            models=models, agents=agents,
            repository_instructions=RepositoryInstructions(()) if resolution is None else resolution.instructions,
            capability_filter=None if resolution is None else resolution.filter,
        )

    async def current_resolution(self) -> "RuntimeFeaturesResolution[AppT] | None":
        current = None if self.source is None else await self.source.resolve()
        if current is not None:
            selected_workspace = current.workspace
            selected_assets = _resolution_asset_readers(current)
            if ((selected_workspace is None) != (self.workspace is None)
                    or (selected_workspace is not None and self.workspace is not None
                        and (selected_workspace.root != self.workspace.root or selected_workspace.policy != self.workspace.policy))
                    or current.workspace_factory is not self.workspace_factory
                    or self.asset_sources.keys() != selected_assets.keys()
                    or any(self.asset_sources[key] is not reader for key, reader in selected_assets.items())
                    or current.execution_commit.buffer is not self.execution_commit.buffer
                    or current.execution_commit.mode != self.execution_commit.mode):
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                              safe_details={"reason": "runtime_resource_replacement"})
        return current

    async def current_binding_source(self) -> "tuple[AgentCompiler, Mapping[tuple[str, int], AgentRecordRule]]":
        current = await self.current_resolution()
        compiler = self.build_compiler(current)
        await self._prepare_runtime_policy(_runtime_feature_policy(_runtime_candidates(current, self._step_contribution)))
        return compiler, {} if current is None else current.record_rules

    async def current_policy(self) -> _RuntimeFeaturePolicy:
        current = await self.current_resolution()
        selected_policy = _runtime_feature_policy(_runtime_candidates(current, self._step_contribution))
        await self._prepare_runtime_policy(selected_policy)
        return selected_policy

    async def current_agent(self, compiled: CompiledAgent) -> CompiledAgent:
        current = self.build_compiler(await self.current_resolution())
        return current.compile_current(compiled.spec, model=compiled.model)

    async def _open_default_steps(self) -> "SqlStepStore":
        if self._default_step_store is None:
            self._default_step_store = await self._persistence.create_step_store()
            self._lifecycle.step_store_cleanup = self._default_step_store.close
        return self._default_step_store

    async def prepare_session_step(self) -> StepPersistence:
        async with self._resource_lock:
            return _StepPersistenceCapability().for_store(await self._open_default_steps())

    async def _prepare_runtime_policy(
        self, selected_policy: _RuntimeFeaturePolicy,
    ) -> "tuple[AbstractCapability[AgentContext[object]], ...]":
        values = selected_policy.capabilities
        async with self._resource_lock:
            for identity in selected_policy.capability_ids:
                store = await self._persistence.capability_store(identity)
                if self.run_store is not None and self.run_store.capability_writes is not None:
                    self.run_store.capability_writes.register_store(
                        identity, store, durable=identity in self._persistence.durable_capability_ids,
                    )
            if any(isinstance(value, _StepPersistenceCapability) for value in values):
                store = await self._open_default_steps()
                values = tuple(
                    value.for_store(store) if isinstance(value, _StepPersistenceCapability) else value
                    for value in values
                )
            if self.run_store is not None:
                for feature in values:
                    for leaf in runtime_feature_leaves(feature):
                        if isinstance(leaf, StepPersistence):
                            self.run_store.bind_step_store(leaf.store)
        return values

    async def prepare_runtime_capabilities(
        self, compiled: CompiledAgent,
    ) -> "tuple[AbstractCapability[AgentContext[object]], ...]":
        return await self._prepare_runtime_policy(_runtime_feature_policy(compiled.runtime_contributions))
