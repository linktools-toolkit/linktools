#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workspace identity, discovery, policy, instructions, and sandbox contracts."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from ._root import (
    PermissionDecision,
    ToolPermissionRule,
    Workspace,
    WorkspacePolicy,
    ToolPermissionPolicy,
    validate_workspace_path,
)

if TYPE_CHECKING:
    from ._access import WorkspaceAccess
    from ._instructions import WorkspaceInstructionResolver
    from ._local_sandbox import LocalWorkspaceBackend
    from ._sandbox import (
        WorkspaceReadPolicy,
        SupportsFileTools, SupportsStdio, SupportsResources, SupportsClose, SupportsCommandJobs,
        WorkspaceOperationRejected,
        WorkspaceResource,
        WorkspaceResourcePath,
        WorkspaceStdioProcess,
        normalize_workspace_input_path,
    )

__all__ = [
    "SupportsFileTools", "SupportsStdio", "SupportsResources", "SupportsClose", "SupportsCommandJobs",
    "WorkspaceReadPolicy",
    "WorkspaceInstructionResolver",
    "PermissionDecision",
    "WorkspaceOperationRejected",
    "WorkspaceResource",
    "WorkspaceResourcePath",
    "WorkspaceStdioProcess",
    "LocalWorkspaceBackend",
    "ToolPermissionRule",
    "Workspace",
    "WorkspaceAccess",
    "WorkspacePolicy",
    "ToolPermissionPolicy",
    "normalize_workspace_input_path",
    "validate_workspace_path",
]

_EXPORT_MODULES = {
    "WorkspaceAccess": "._access",
    "WorkspaceInstructionResolver": "._instructions",
    "LocalWorkspaceBackend": "._local_sandbox",
    "WorkspaceReadPolicy": "._sandbox",
    "SupportsFileTools": "._sandbox",
    "SupportsStdio": "._sandbox",
    "SupportsResources": "._sandbox",
    "SupportsClose": "._sandbox",
    "SupportsCommandJobs": "._sandbox",
    "WorkspaceOperationRejected": "._sandbox",
    "WorkspaceResource": "._sandbox",
    "WorkspaceResourcePath": "._sandbox",
    "WorkspaceStdioProcess": "._sandbox",
    "normalize_workspace_input_path": "._sandbox",
}


# Reload retains module globals; refresh the exports from their owners.
for _export in _EXPORT_MODULES:
    globals().pop(_export, None)
del _export


def __getattr__(name: str) -> object:
    """Load the owning implementation only when a public workspace export is used."""
    if name not in __all__ or (module := _EXPORT_MODULES.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
