#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The single ContainerManager instance backing every ct-cntr command, plus
completion helpers shared by the command modules below."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..manager import ContainerManager

manager: "ContainerManager"


def _get_manager() -> "ContainerManager":
    shared = globals().get("manager")
    if shared is None:
        from linktools.core import environ
        from ..manager import ContainerManager

        shared = ContainerManager(environ)
        globals()["manager"] = shared
    return shared


def __getattr__(name: str) -> object:
    if name == "manager":
        return _get_manager()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def iter_container_names() -> "list[str]":
    return [container.name for container in _get_manager().containers.values()]


def iter_installed_container_names() -> "list[str]":
    return [container.name for container in _get_manager().installed_state.get()]
