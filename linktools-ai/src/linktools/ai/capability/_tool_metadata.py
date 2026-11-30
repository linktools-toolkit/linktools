#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Tool metadata keys and strict metadata parsing."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast, get_args

from ..errors import AIError, ErrorCode

TOOL_EFFECT_POLICY_METADATA_KEY = "linktools.ai.effect_policy"
TOOL_PLAN_SAFE_METADATA_KEY = "linktools.ai.plan_safe"
TOOL_CLASS_METADATA_KEY = "linktools.ai.tool_class"
TOOL_MCP_SELECTOR_METADATA_KEY = "linktools.ai.mcp_selector"
TOOL_PATH_FIELDS_METADATA_KEY = "linktools.ai.path_fields"
TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY = (
    "linktools.ai.compaction_keep_result"
)
TOOL_CONTEXT_DEDUPE_METADATA_KEY = "linktools.ai.context_dedupe"

_TOOL_PREVIEW_FIELD = "linktools.ai.argument_preview_field"


class _RegisteredPreviewField(str):
    """Only native tool registration opts in; serialized metadata is not authority."""


def _registered_preview(field: str) -> dict[str, object]:
    return {_TOOL_PREVIEW_FIELD: _RegisteredPreviewField(field)}


def tool_argument_preview_field(metadata: Mapping[str, object] | None) -> str | None:
    field = None if metadata is None else metadata.get(_TOOL_PREVIEW_FIELD)
    return field if isinstance(field, _RegisteredPreviewField) else None


def durable_tool_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Exclude native display registration from durable tool descriptions."""
    if not isinstance(metadata, Mapping) or tool_argument_preview_field(metadata) is None:
        return metadata
    return {name: value for name, value in metadata.items() if name != _TOOL_PREVIEW_FIELD}


ToolEffectPolicy = Literal["none", "replay_safe", "non_replay_safe"]
ToolClass = Literal[
    "business",
    "filesystem.read",
    "filesystem.write",
    "shell",
    "memory",
    "mcp",
]
ToolContextDedupe = Literal["workspace_file_read_v1"]

_TOOL_EFFECTS = frozenset(get_args(ToolEffectPolicy))
_TOOL_CLASSES = frozenset(get_args(ToolClass))
_TOOL_CONTEXT_DEDUPE = frozenset(get_args(ToolContextDedupe))


def is_tool_effect_policy(value: str) -> bool:
    """Test a Tool effect policy without applying caller-specific errors."""
    return value in _TOOL_EFFECTS


def is_tool_class(value: str) -> bool:
    """Test a Tool class without applying caller-specific errors."""
    return value in _TOOL_CLASSES


def tool_metadata(
    *,
    effect_policy: ToolEffectPolicy | None = None,
    plan_safe: bool | None = None,
    tool_class: ToolClass | None = None,
    path_fields: Sequence[str] | None = None,
    compaction_keep_result: bool | None = None,
    context_dedupe: ToolContextDedupe | None = None,
    base: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build Tool metadata while preserving unrelated upstream metadata."""
    metadata = {} if base is None else dict(base)
    if effect_policy is not None:
        metadata[TOOL_EFFECT_POLICY_METADATA_KEY] = effect_policy
    if plan_safe is not None:
        metadata[TOOL_PLAN_SAFE_METADATA_KEY] = plan_safe
    if tool_class is not None:
        metadata[TOOL_CLASS_METADATA_KEY] = tool_class
    if path_fields is not None:
        if isinstance(path_fields, (str, bytes, bytearray)):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        metadata[TOOL_PATH_FIELDS_METADATA_KEY] = list(path_fields)
    if compaction_keep_result is not None:
        metadata[TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY] = (
            compaction_keep_result
        )
    if context_dedupe is not None:
        metadata[TOOL_CONTEXT_DEDUPE_METADATA_KEY] = context_dedupe
    validate_tool_metadata(metadata)
    return metadata


def validate_tool_metadata(
    metadata: Mapping[str, object] | None,
    *,
    require_effect_policy: bool = False,
    require_tool_class: bool = False,
) -> None:
    """Validate LinkTools Tool metadata without coercing any value."""
    if metadata is None:
        if require_effect_policy or require_tool_class:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        return
    if not isinstance(metadata, Mapping):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    effect_policy = metadata.get(TOOL_EFFECT_POLICY_METADATA_KEY)
    if effect_policy is not None or TOOL_EFFECT_POLICY_METADATA_KEY in metadata:
        if not isinstance(effect_policy, str) or not is_tool_effect_policy(effect_policy):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
    elif require_effect_policy:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    for key in (
        TOOL_PLAN_SAFE_METADATA_KEY,
        TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY,
    ):
        if key in metadata and type(metadata[key]) is not bool:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    tool_class = metadata.get(TOOL_CLASS_METADATA_KEY)
    if tool_class is not None or TOOL_CLASS_METADATA_KEY in metadata:
        if not isinstance(tool_class, str) or not is_tool_class(tool_class):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
    elif require_tool_class:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    path_fields = metadata.get(TOOL_PATH_FIELDS_METADATA_KEY)
    if path_fields is not None or TOOL_PATH_FIELDS_METADATA_KEY in metadata:
        if not isinstance(path_fields, (list, tuple)):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        if any(
            not isinstance(field, str) or not field
            for field in path_fields
        ):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        if len(path_fields) != len(set(path_fields)):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    context_dedupe = metadata.get(TOOL_CONTEXT_DEDUPE_METADATA_KEY)
    if context_dedupe is not None or TOOL_CONTEXT_DEDUPE_METADATA_KEY in metadata:
        if not isinstance(context_dedupe, str) or context_dedupe not in _TOOL_CONTEXT_DEDUPE:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})


def tool_effect_policy_from_metadata(
    metadata: Mapping[str, object] | None,
    *,
    require: bool = False,
) -> ToolEffectPolicy | None:
    validate_tool_metadata(metadata, require_effect_policy=require)
    value = (
        None
        if metadata is None
        else metadata.get(TOOL_EFFECT_POLICY_METADATA_KEY)
    )
    return cast("ToolEffectPolicy | None", value)


def tool_plan_safe_from_metadata(metadata: Mapping[str, object] | None) -> bool:
    validate_tool_metadata(metadata)
    value = None if metadata is None else metadata.get(TOOL_PLAN_SAFE_METADATA_KEY)
    return False if value is None else cast(bool, value)


def tool_class_from_metadata(
    metadata: Mapping[str, object] | None,
) -> ToolClass | None:
    validate_tool_metadata(metadata)
    value = None if metadata is None else metadata.get(TOOL_CLASS_METADATA_KEY)
    return cast("ToolClass | None", value)


def tool_path_fields_from_metadata(
    metadata: Mapping[str, object] | None,
) -> tuple[str, ...]:
    validate_tool_metadata(metadata)
    value = None if metadata is None else metadata.get(TOOL_PATH_FIELDS_METADATA_KEY)
    return () if value is None else tuple(cast(Sequence[str], value))


def tool_compaction_keep_result_from_metadata(
    metadata: Mapping[str, object] | None,
) -> bool:
    validate_tool_metadata(metadata)
    value = (
        None
        if metadata is None
        else metadata.get(TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY)
    )
    return False if value is None else cast(bool, value)


def tool_context_dedupe_from_metadata(
    metadata: Mapping[str, object] | None,
) -> ToolContextDedupe | None:
    validate_tool_metadata(metadata)
    value = (
        None
        if metadata is None
        else metadata.get(TOOL_CONTEXT_DEDUPE_METADATA_KEY)
    )
    return cast("ToolContextDedupe | None", value)


__all__ = [
    "TOOL_CLASS_METADATA_KEY",
    "TOOL_MCP_SELECTOR_METADATA_KEY",
    "TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY",
    "TOOL_CONTEXT_DEDUPE_METADATA_KEY",
    "durable_tool_metadata",
    "tool_argument_preview_field",
    "TOOL_EFFECT_POLICY_METADATA_KEY",
    "TOOL_PATH_FIELDS_METADATA_KEY",
    "TOOL_PLAN_SAFE_METADATA_KEY",
    "ToolClass",
    "ToolContextDedupe",
    "ToolEffectPolicy",
    "is_tool_class",
    "is_tool_effect_policy",
    "tool_class_from_metadata",
    "tool_compaction_keep_result_from_metadata",
    "tool_context_dedupe_from_metadata",
    "tool_effect_policy_from_metadata",
    "tool_path_fields_from_metadata",
    "tool_plan_safe_from_metadata",
    "tool_metadata",
    "validate_tool_metadata",
]
