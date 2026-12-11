#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Projection of authorized data at an Agent result boundary."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

from pydantic_ai.capabilities import AbstractCapability

from ..core import ExecutionStatus, JsonValue, canonical_json_bytes, normalize_json_value
from ..errors import AIError, ErrorCode
from ._base import BaseCapability
from ._context import AgentContext

AppT = TypeVar("AppT")


@dataclass(frozen=True, slots=True)
class AgentResultContext:
    """Authorized execution identity and independently eligible legacy data."""

    execution_id: str
    tenant_id: str
    status: ExecutionStatus
    data: Mapping[str, JsonValue] | None = field(repr=False)


class AgentResultCapability(BaseCapability[AgentContext[AppT]], Generic[AppT]):
    """Assemble optional data before the receiving tool result is committed.

    Register directly with RuntimeFeatures at Agent scope and select it on the
    returning Agent. Change its revision when behavior changes. Do not write or
    rerun work here: recovery can reconstruct a missing parent receipt from
    the terminal child. Already committed receipts do not repeat this callback.
    Drain in-flight handoffs before removing the registration: a frozen
    capability reference has no hook-kind marker, so removing it cannot be
    distinguished from an unrelated capability at projection time.
    """

    async def agent_result(self, result: AgentResultContext) -> Mapping[str, JsonValue] | None:
        """Return data, or preserve the original eligible data if None."""
        return None

    @classmethod
    def collect(cls, value: AbstractCapability[AgentContext[AppT]]) -> tuple[AgentResultCapability[AppT], ...]:
        projectors: list[AgentResultCapability[AppT]] = []

        def collect(capability: AbstractCapability[AgentContext[AppT]]) -> None:
            if isinstance(capability, cls):
                projectors.append(capability)

        value.apply(collect)
        return tuple(projectors)

    @classmethod
    async def project(
        cls, capabilities: Sequence[AgentResultCapability[AppT]], result: AgentResultContext,
    ) -> dict[str, JsonValue] | None:
        data = None if result.data is None else dict(result.data)
        try:
            for capability in capabilities:
                # Do not lend writable children of authoritative data.
                current = None if data is None else json.loads(canonical_json_bytes(data))
                projected = await capability.agent_result(replace(result, data=current))
                if projected is not None:
                    if not isinstance(projected, Mapping):
                        raise TypeError("agent_result must return a mapping or None")
                    data = json.loads(canonical_json_bytes(normalize_json_value(projected)))
        except Exception as error:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={"phase": "agent_result"}) from error
        return data


__all__ = ["AgentResultCapability", "AgentResultContext"]
