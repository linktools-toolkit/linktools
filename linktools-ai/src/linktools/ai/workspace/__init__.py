#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workspace identity, discovery, policy, instructions, and sandbox contracts."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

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

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
