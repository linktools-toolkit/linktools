#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-execution application context exposed to LinkTools tools."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Generic, TypeVar, TYPE_CHECKING

from ..core import (
    CorrelationData,
    ImmutableJsonMapping,
    JsonValue,
    Principal,
    normalize_correlation,
    validate_memory_scope,
    validate_persistence_namespace,
)
from ._services import AgentServices

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage

    from ..execution import ExecutionInputContext
    from ..model import AttachmentScope
    from ..spec import CapabilityRef
    from ._tool_identity import ToolCallIdentity

AppT = TypeVar("AppT")


@dataclass(frozen=True, slots=True)
class AgentContext(Generic[AppT]):
    """Invocation services and detached views of the original admitted input.

    ``input_context`` and ``original_input`` come from the execution's existing
    context and user-input owners. They do not track live session updates and
    are not authorization grants. ``None`` means no captured view was supplied,
    as with a caller-created context outside Runtime. The selected_capabilities
    field identifies the Agent capabilities in the verified admitted binding,
    not the current catalog. Membership is informational, not an authorization grant.
    """

    app: AppT
    principal: Principal
    namespace: str
    session_id: "str | None"
    execution_id: str
    session_metadata: Mapping[str, JsonValue]
    memory_scope: "str | None" = None
    correlation: CorrelationData = field(default_factory=dict)
    deadline_at: datetime | None = None
    root_execution_id: str | None = None
    parent_execution_id: str | None = None
    agent_id: str | None = None
    agent_run_seq: int | None = None
    tool_call: "ToolCallIdentity | None" = None
    input_context: "ExecutionInputContext | None" = field(default=None, repr=False)
    original_input: Mapping[str, JsonValue] | None = field(default=None, repr=False)
    selected_capabilities: "tuple[CapabilityRef, ...]" = ()
    services: AgentServices = field(default_factory=AgentServices, repr=False, compare=False)

    _tool_messages: "Sequence[ModelMessage]" = field(default=(), repr=False, compare=False)
    _tool_frontier: int = field(default=0, repr=False, compare=False)

    @property
    def attachments(self) -> "AttachmentScope":
        """Attachment actions and the current tool's reusable reference view."""
        from ..model import AttachmentScope

        identity = self.tool_call
        return AttachmentScope(
            self.execution_id,
            None if identity is None else identity.tool_call_id,
            None if identity is None else identity.tool_name,
            None if identity is None else identity.agent_run_id,
            self._tool_messages,
            self._tool_frontier,
        )

    def with_tool_call(self, identity: "ToolCallIdentity", history: "Sequence[ModelMessage]") -> "AgentContext[AppT]":
        """Bind a tool call to the already loaded request history without copying it."""
        return replace(self, tool_call=identity, _tool_messages=history, _tool_frontier=len(history))

    def __post_init__(self) -> None:
        if self.deadline_at is not None and (
            not isinstance(self.deadline_at, datetime)
            or self.deadline_at.utcoffset() is None
        ):
            raise ValueError("deadline_at must be a timezone-aware datetime")
        if not isinstance(self.principal, Principal):
            raise TypeError("principal must be Principal")
        object.__setattr__(
            self,
            "namespace",
            validate_persistence_namespace(self.namespace),
        )
        if self.session_id is not None and (
            not isinstance(self.session_id, str) or not self.session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string or None")
        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")
        if self.memory_scope is not None:
            object.__setattr__(
                self,
                "memory_scope",
                validate_memory_scope(self.memory_scope),
            )
        object.__setattr__(
            self,
            "session_metadata",
            ImmutableJsonMapping(dict(self.session_metadata)),
        )
        object.__setattr__(
            self,
            "correlation",
            normalize_correlation(self.correlation),
        )
        object.__setattr__(self, "selected_capabilities", tuple(self.selected_capabilities))
        if self.original_input is not None and not isinstance(self.original_input, ImmutableJsonMapping):
            object.__setattr__(
                self,
                "original_input",
                ImmutableJsonMapping(self.original_input, allow_empty_keys=True),
            )


__all__ = ["AgentContext"]
