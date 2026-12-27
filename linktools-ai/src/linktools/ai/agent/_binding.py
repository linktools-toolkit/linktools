#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable exact Agent execution binding contract."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..core import ImmutableJsonMapping, JsonValue, canonical_sha256
from ..errors import AIError, ErrorCode
from ..spec import (
    AgentSpec,
    RepositoryInstructions,
    AgentSpecCodec,
    CapabilityRef,
    SubagentRef,
    binding_digest_payload,
)
from ._output import OutputBinding, OutputMode
from ._record import AgentRecording

if TYPE_CHECKING:
    from ._compiled import CompiledAgent

_BINDING_VERSION = 1
_BINDING_FIELDS = frozenset(
    {
        "version",
        "agent_spec",
        "model_contract",
        "selected",
        "subagents",
        "output_mode",
        "output_schema",
    }
)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class AgentBindingContract:
    """Persist Agent semantics and admitted capability identities."""

    agent_spec: AgentSpec
    # Captured diagnostic configuration is not registered-model identity.
    model_contract: Mapping[str, JsonValue] = field(compare=False)
    selected: "tuple[CapabilityRef, ...]"
    subagents: "tuple[SubagentRef, ...]"
    output_mode: OutputMode
    output_schema: Mapping[str, JsonValue]
    subagent_bindings: "tuple[AgentBindingContract, ...]" = ()
    _wire_extensions: Mapping[str, JsonValue] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )
    _agent_spec_extensions: Mapping[str, JsonValue] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )
    _binding_digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.agent_spec, AgentSpec) or self.output_mode not in ("text", "structured"):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "agent_spec_or_output_mode_invalid"},
            )
        if self.agent_spec.tool_retries is None or self.agent_spec.output_retries is None:
            raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "agent retry limits must be resolved")
        try:
            model_contract = ImmutableJsonMapping(self.model_contract)
            output_schema = ImmutableJsonMapping(self.output_schema)
            wire_extensions = ImmutableJsonMapping(self._wire_extensions)
            agent_spec_extensions = ImmutableJsonMapping(
                self._agent_spec_extensions
            )
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "model_contract_or_output_schema_not_json"},
            ) from error
        object.__setattr__(self, "model_contract", model_contract)
        object.__setattr__(self, "output_schema", output_schema)
        object.__setattr__(self, "_wire_extensions", wire_extensions)
        object.__setattr__(
            self,
            "_agent_spec_extensions",
            agent_spec_extensions,
        )
        if (
            any(not isinstance(ref, CapabilityRef) or ref.kind != "capability" for ref in self.selected)
            or len({ref.id for ref in self.selected}) != len(self.selected)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "selected_capability_refs_invalid_or_duplicate"},
            )
        object.__setattr__(self, "selected", tuple(self.selected))
        subagents = tuple(sorted(self.subagents, key=lambda item: item.id))
        if subagents != self.subagents or len({item.id for item in subagents}) != len(subagents):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "subagent_refs_unsorted_or_duplicate"},
            )
        child_bindings = tuple(
            sorted(
                self.subagent_bindings,
                key=lambda item: item.agent_spec.id,
            )
        )
        if (
            child_bindings != self.subagent_bindings
            or any(
                not isinstance(item, AgentBindingContract)
                or item.subagents
                or item.subagent_bindings
                for item in child_bindings
            )
            or len({item.agent_spec.id for item in child_bindings})
            != len(child_bindings)
            or (
                child_bindings
                and tuple((item.agent_spec.id, item.agent_spec.revision) for item in child_bindings)
                != tuple((item.id, item.revision) for item in self.subagents)
            )
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "child_bindings_invalid_or_subagent_identity_mismatch"},
            )
        object.__setattr__(
            self,
            "_binding_digest",
            canonical_sha256(binding_digest_payload(self.to_payload())),
        )

    @property
    def capability_refs(self) -> "tuple[CapabilityRef, ...]":
        """Admitted run hooks and direct child Agents, not per-call tool use."""
        return self.selected + tuple(
            CapabilityRef(ref.kind, ref.id, ref.revision)
            for ref in self.subagents
        )

    @property
    def subagent_ids(self) -> "tuple[str, ...]":
        return tuple(item.id for item in self.subagents)

    @property
    def subagent_binding_map(
        self,
    ) -> "Mapping[str, AgentBindingContract]":
        return {
            item.agent_spec.id: item
            for item in self.subagent_bindings
        }

    @property
    def binding_digest(self) -> str:
        return self._binding_digest

    def matches_declaration(self, other: "AgentBindingContract") -> bool:
        """Compare declared behavior without replacing admitted display metadata."""
        if not isinstance(other, AgentBindingContract):
            return False
        codec = AgentSpecCodec()
        return (
            codec.to_contract_payload(self.agent_spec) == codec.to_contract_payload(other.agent_spec)
            and self.capability_refs == other.capability_refs
            and self.output_mode == other.output_mode
            and self.output_schema == other.output_schema
            and len(self.subagent_bindings) == len(other.subagent_bindings)
            and all(left.matches_declaration(right) for left, right in zip(
                self.subagent_bindings, other.subagent_bindings, strict=True,
            ))
        )

    def to_payload(self) -> "dict[str, JsonValue]":
        agent_spec = AgentSpecCodec().to_wire_payload(self.agent_spec)
        for key, value in self._agent_spec_extensions.items():
            agent_spec.setdefault(key, value)
        payload: dict[str, JsonValue] = {
            "version": _BINDING_VERSION,
            "agent_spec": agent_spec,
            "model_contract": dict(self.model_contract),
            "selected": [item.to_payload() for item in self.selected],
            "subagents": [item.to_payload() for item in self.subagents],
            "output_mode": self.output_mode,
            "output_schema": dict(self.output_schema),
        }
        if self.subagent_bindings:
            payload["subagent_bindings"] = [
                item.to_payload()
                for item in self.subagent_bindings
            ]
        for key, value in self._wire_extensions.items():
            payload.setdefault(key, value)
        return payload

    @classmethod
    def from_payload(cls, value: object) -> "AgentBindingContract":
        if not isinstance(value, Mapping) or not _BINDING_FIELDS.issubset(value):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "agent_binding_fields_missing"},
            )
        version = value["version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version < 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "agent_binding_version_invalid"},
            )
        if version != _BINDING_VERSION:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        selected = value["selected"]
        subagents = value["subagents"]
        mode = value["output_mode"]
        if (
            not isinstance(selected, list)
            or not isinstance(subagents, list)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "selected_capability_or_subagent_refs_not_array"},
            )
        try:
            agent_spec_payload = _require_mapping(value["agent_spec"])
            agent_spec_codec = AgentSpecCodec()
            agent_spec = agent_spec_codec.from_payload(agent_spec_payload)
            canonical_agent_spec = agent_spec_codec.to_wire_payload(agent_spec)
            agent_spec_extensions = {
                key: item
                for key, item in agent_spec_payload.items()
                if key not in canonical_agent_spec
            }
            subagent_bindings = (
                ()
                if "subagent_bindings" not in value
                else _decode_subagent_bindings(value["subagent_bindings"])
            )
            wire_extensions = {
                key: item
                for key, item in value.items()
                if key not in _BINDING_FIELDS
                and key != "subagent_bindings"
            }
            return cls(
                agent_spec=agent_spec,
                model_contract=_require_mapping(value["model_contract"]),
                selected=tuple(CapabilityRef.from_payload(item) for item in selected),
                subagents=tuple(SubagentRef.from_payload(item) for item in subagents),
                output_mode=mode,
                output_schema=_require_mapping(value["output_schema"]),
                subagent_bindings=subagent_bindings,
                _wire_extensions=wire_extensions,
                _agent_spec_extensions=agent_spec_extensions,
            )
        except AIError:
            raise
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "agent_binding_field_decode_failed"},
            ) from error


@dataclass(frozen=True, slots=True)
class AgentBinding:
    compiled_agent: "CompiledAgent"
    output_binding: OutputBinding
    binding_contract: AgentBindingContract
    # Current declaration rules travel only with this operation, not its durable contract.
    repository_instructions: RepositoryInstructions | None = field(default=None, compare=False, repr=False)
    recording: AgentRecording | None = field(default=None, compare=False, repr=False, kw_only=True)

    def __post_init__(self) -> None:
        from ._compiled import CompiledAgent

        if (
            not isinstance(self.compiled_agent, CompiledAgent)
            or not isinstance(self.output_binding, OutputBinding)
            or not isinstance(self.binding_contract, AgentBindingContract)
            or (
                self.compiled_agent.spec is not self.binding_contract.agent_spec
                and AgentSpecCodec().to_contract_payload(self.compiled_agent.spec)
                != AgentSpecCodec().to_contract_payload(self.binding_contract.agent_spec)
            )
            or _compiled_agent_selected_refs(self.compiled_agent) != self.binding_contract.selected
            or self.compiled_agent.selected_subagents != self.binding_contract.subagent_ids
            or self.output_binding.mode != self.binding_contract.output_mode
            or self.output_binding.schema_definition != dict(self.binding_contract.output_schema)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "compiled_agent_or_output_mismatch"},
            )

        if self.recording is not None and (
            not isinstance(self.recording, AgentRecording)
            or {field: ref for field, (ref, _) in self.recording.slots.items()}
            != self.binding_contract.agent_spec.record
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_binding", "reason": "recording_binding_mismatch"},
            )

    @property
    def binding_digest(self) -> str:
        return self.binding_contract.binding_digest

    @property
    def output_type(self) -> "type[object]":
        return self.output_binding.runtime_output_type


def _compiled_agent_selected_refs(
    compiled_agent: "CompiledAgent",
) -> "tuple[CapabilityRef, ...]":
    return tuple(
        CapabilityRef(
            candidate.kind,
            candidate.id,
            candidate.revision,
        )
        for candidate in compiled_agent.selected_capabilities
    )


def _decode_subagent_bindings(
    value: object,
) -> "tuple[AgentBindingContract, ...]":
    if not isinstance(value, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "agent_binding", "reason": "child_bindings_not_array"},
        )
    return tuple(
        AgentBindingContract.from_payload(item)
        for item in value
    )


def _require_mapping(value: object) -> "dict[str, object]":
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "agent_binding", "reason": "binding_field_not_object"},
        )
    return dict(value)


__all__ = ["AgentBinding", "AgentBindingContract", "SubagentRef"]
