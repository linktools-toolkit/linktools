#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-owned attachment completion intents and native success receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.messages import ToolReturn, ToolReturnPart

from ._referenced_content import _attachment_group, _is_attachment_group


_COMPLETION_KEY = "linktools.ai.attachment_completion"


@dataclass(frozen=True, slots=True)
class _AttachmentCompletion:
    execution_id: str
    tool_call_id: str
    tool_name: str
    groups: tuple[str, ...]


def request_attachment_completion(
    group: str, result: Any, *, execution_id: str, tool_call_id: str, tool_name: str,
) -> ToolReturn:
    """Annotate a host tool return; only the owning invocation may seal it."""
    group = _attachment_group(group)
    value = result if isinstance(result, ToolReturn) else ToolReturn(return_value=result)
    metadata = value.metadata
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("attachment completion needs mapping ToolReturn metadata")
    marker = metadata.get(_COMPLETION_KEY) if metadata is not None else None
    groups = ()
    if isinstance(marker, _AttachmentCompletion) and (
        marker.execution_id, marker.tool_call_id, marker.tool_name
    ) == (execution_id, tool_call_id, tool_name):
        groups = marker.groups
    intent = _AttachmentCompletion(execution_id, tool_call_id, tool_name, tuple(dict.fromkeys((*groups, group))))
    return replace(value, metadata={**(metadata or {}), _COMPLETION_KEY: intent})


def split_attachment_completion(result: Any) -> tuple[Any, _AttachmentCompletion | None]:
    """Remove reserved metadata from every newly returned tool value."""
    if not isinstance(result, ToolReturn) or not isinstance(metadata := result.metadata, Mapping):
        return result, None
    if _COMPLETION_KEY not in metadata:
        return result, None
    copied = dict(metadata)
    intent = copied.pop(_COMPLETION_KEY)
    return replace(result, metadata=copied), intent if isinstance(intent, _AttachmentCompletion) else None


def seal_attachment_completion(
    result: Any, intent: _AttachmentCompletion | None, *, execution_id: str, tool_call_id: str, tool_name: str,
) -> Any:
    """Write one replayable receipt only for this successfully returned invocation."""
    if intent is None or (intent.execution_id, intent.tool_call_id, intent.tool_name) != (
        execution_id, tool_call_id, tool_name
    ):
        return result
    value = result if isinstance(result, ToolReturn) else ToolReturn(return_value=result)
    metadata = value.metadata
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("attachment completion needs mapping ToolReturn metadata")
    return replace(value, metadata={**(metadata or {}), _COMPLETION_KEY: {
        "execution_id": execution_id, "tool_call_id": tool_call_id, "tool_name": tool_name,
        "groups": list(intent.groups),
    }})


def attachment_completion_groups(part: ToolReturnPart, execution_id: str) -> tuple[str, ...]:
    """Read a successful receipt bound to the actual producer, never result JSON."""
    if part.outcome != "success" or not isinstance(part.metadata, Mapping):
        return ()
    marker = part.metadata.get(_COMPLETION_KEY)
    if not isinstance(marker, Mapping) or set(marker) != {"execution_id", "tool_call_id", "tool_name", "groups"}:
        return ()
    if (marker["execution_id"], marker["tool_call_id"], marker["tool_name"]) != (
        execution_id, part.tool_call_id, part.tool_name
    ):
        return ()
    groups = marker["groups"]
    if not isinstance(groups, list) or not groups or not all(_is_attachment_group(group) for group in groups):
        return ()
    return tuple(dict.fromkeys(groups))
