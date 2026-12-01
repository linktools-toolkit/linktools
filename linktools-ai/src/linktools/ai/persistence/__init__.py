#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared persistence ownership and physical resource declarations."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

from ..core import PersistenceDomain
from ._plan import PersistencePlan
from ._root import PersistenceStorage, StateTurnResources

if TYPE_CHECKING:
    from ._message_root import NativeMessageRoot, NativeMessageSlice
    from ._native_checkpoint import NativeCheckpoint
    from ._native_tool_error import NativeToolErrorReference
    from ._runtime_state import Persistence, PersistenceStatus
    from ._step_backup import NativeStepBackup
    from ._step_store import PreparedStep, SqlStepStore, StepWriteReceipt, StepContentCleanupResult
    from ._transcript_staging import MessageArchive, MessageSnapshot

__all__ = [
    "NativeToolErrorReference", "MessageArchive", "MessageSnapshot", "NativeStepBackup",
    "NativeCheckpoint", "NativeMessageRoot", "NativeMessageSlice", "Persistence", "PersistenceStorage",
    "StateTurnResources", "PersistencePlan", "PersistenceStatus", "PersistenceDomain", "SqlStepStore",
    "PreparedStep", "StepWriteReceipt", "StepContentCleanupResult",
]

_EXPORT_MODULES = {
    "NativeToolErrorReference": "._native_tool_error",
    "MessageArchive": "._transcript_staging",
    "MessageSnapshot": "._transcript_staging",
    "NativeStepBackup": "._step_backup",
    "NativeCheckpoint": "._native_checkpoint",
    "NativeMessageRoot": "._message_root",
    "NativeMessageSlice": "._message_root",
    "Persistence": "._runtime_state",
    "PersistenceStatus": "._runtime_state",
    "SqlStepStore": "._step_store",
    "PreparedStep": "._step_store",
    "StepWriteReceipt": "._step_store",
    "StepContentCleanupResult": "._step_store",
}

# reload preserves the module dictionary, including cached exports.

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
