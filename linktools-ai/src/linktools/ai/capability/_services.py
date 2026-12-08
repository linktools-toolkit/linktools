#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Typed services supplied by the host for one execution scope."""

from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from ..errors import AIError, ErrorCode

_ServiceT = TypeVar("_ServiceT")


@dataclass(frozen=True, eq=False)
class ServiceKey(Generic[_ServiceT]):
    """A capability-owned service key; its name is only for diagnostics."""

    name: str


class AgentServices:
    """An execution's registered services, without owning their lifetime."""

    __slots__ = ("_values",)

    def __init__(self) -> None:
        self._values: dict[object, object] = {}

    def with_service(self, key: ServiceKey[_ServiceT], service: _ServiceT) -> "AgentServices":
        """Return a new scope; registering an existing key is a conflict."""
        if key in self._values:
            raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={
                "service": key.name, "reason": "service_already_registered",
            })
        services = AgentServices()
        services._values.update(self._values)
        services._values[key] = service
        return services

    def get(self, key: ServiceKey[_ServiceT]) -> _ServiceT | None:
        """Return the registered service, if this scope provides it."""
        return cast("_ServiceT | None", self._values.get(key))


__all__ = ["AgentServices", "ServiceKey"]
