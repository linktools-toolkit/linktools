#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Principal authorization boundary."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from ..errors import AIError, ErrorCode
from ._validation import validate_principal_id, validate_resource_id, validate_tenant_id
from ._value import Principal, PrincipalKind, ResourceKind


class AuthorizationAction(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    EXECUTION_RUN = "execution.run"
    EXECUTION_READ = "execution.read"
    EXECUTION_CAPTURE_INPUT = "execution.capture_input"
    EXECUTION_CANCEL = "execution.cancel"
    EXECUTION_RECOVER = "execution.recover"
    SESSION_CREATE = "session.create"
    SESSION_READ = "session.read"
    SESSION_UPDATE = "session.update"
    SESSION_CLOSE = "session.close"
    TASK_RUN = "task.run"
    TASK_READ = "task.read"
    TASK_CAPTURE_GRAPH = "task.capture_graph"
    TASK_CANCEL = "task.cancel"
    EVALUATION_RUN = "evaluation.run"
    EVALUATION_READ = "evaluation.read"
    EVALUATION_COMPARE = "evaluation.compare"
    EVALUATION_DATASET_PUBLISH = "evaluation.dataset.write"
    EVALUATION_DATASET_READ = "evaluation.dataset.read"
    EVALUATION_EVIDENCE_READ = "evaluation.evidence.read"
    EVALUATION_CANCEL = "evaluation.cancel"
    EVALUATION_RESCORE = "evaluation.rescore"
    EVALUATION_HUMAN_SCORE = "evaluation.human_score.submit"
    EVALUATION_RECONCILE = "evaluation.reconcile"
    EVALUATION_PURGE = "evaluation.purge"
    APPROVAL_READ = "approval.read"
    APPROVAL_DECIDE = "approval.decide"
    EXTERNAL_READ = "external.read"
    EXTERNAL_SUPPLY = "external.supply"
    EVENT_READ = "event.read"
    ARTIFACT_READ = "artifact.read"


@dataclass(frozen=True, slots=True)
class ResourceRef:
    kind: ResourceKind
    id: str
    tenant_id: str
    owner_principal_id: "str | None" = None

    def __post_init__(self) -> None:
        try:
            kind = ResourceKind(self.kind)
            validate_resource_id(self.id)
            validate_tenant_id(self.tenant_id)
            if self.owner_principal_id is not None:
                validate_principal_id(self.owner_principal_id)
        except (AIError, ValueError) as error:
            raise ValueError("resource reference is incomplete") from error
        object.__setattr__(self, "kind", kind)


class AuthorizationPolicy(Protocol):
    async def authorize(
        self,
        principal: Principal,
        action: AuthorizationAction,
        resource: ResourceRef,
    ) -> None: ...


@runtime_checkable
class SessionListingAuthorization(AuthorizationPolicy, Protocol):
    """Optional policy for listing sessions in a host-authorized ID namespace."""

    async def session_list_prefix(self, principal: Principal) -> "str | None":
        """Return the caller's nonempty session ID prefix, or deny implicit listing."""
        ...


@runtime_checkable
class SessionToolReturnAuthorization(AuthorizationPolicy, Protocol):
    """Optional host grant for reading selected business tool returns."""

    async def session_tool_return_names(
        self, principal: Principal, session_id: str, turn: ResourceRef,
    ) -> "frozenset[str]":
        """Return the tool names explicitly granted on the exact authorized turn."""
        ...


def service_principal(tenant_id: str, principal_id: str) -> Principal:
    return Principal(principal_id=principal_id, tenant_id=tenant_id, kind=PrincipalKind.SERVICE.value)


class TenantAuthorizationPolicy:
    """Default tenant and resource-owner policy for local and service roots."""

    def __init__(self, tenant_id: "str | None" = None) -> None:
        if tenant_id is not None:
            validate_tenant_id(tenant_id)
        self._tenant_id = tenant_id

    async def authorize(
        self,
        principal: Principal,
        action: AuthorizationAction,
        resource: ResourceRef,
    ) -> None:
        if (
            principal.tenant_id != resource.tenant_id
            or self._tenant_id is not None
            and principal.tenant_id != self._tenant_id
        ):
            raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})
        if resource.owner_principal_id is not None and resource.owner_principal_id != principal.principal_id:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})
        if principal.kind == PrincipalKind.LOCAL_TRUSTED.value and action not in {
            AuthorizationAction.EXECUTION_RUN,
            AuthorizationAction.EXECUTION_READ,
            AuthorizationAction.EXECUTION_CANCEL,
            AuthorizationAction.EXECUTION_RECOVER,
            AuthorizationAction.SESSION_CREATE,
            AuthorizationAction.SESSION_READ,
            AuthorizationAction.SESSION_UPDATE,
            AuthorizationAction.SESSION_CLOSE,
            AuthorizationAction.EVENT_READ,
            AuthorizationAction.TASK_RUN,
            AuthorizationAction.TASK_READ,
            AuthorizationAction.TASK_CANCEL,
        }:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})


__all__ = ["AuthorizationAction", "AuthorizationPolicy", "ResourceRef", "SessionListingAuthorization", "SessionToolReturnAuthorization", "TenantAuthorizationPolicy", "service_principal"]
