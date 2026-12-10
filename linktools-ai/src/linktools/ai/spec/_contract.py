#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Immutable declaration contracts for Agent, Skill, and MCP specifications."""

import math
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal
from urllib.parse import urlsplit

from ..asset import AssetKey
from ..core import (
    ImmutableJsonMapping,
    JsonValue,
    ThinkingEffort,
    ThinkingValue,
    normalize_json_value,
    normalize_thinking,
    validate_logical_id,
)
from ..core.defaults import DEFAULTS
from ..errors import AIError, ErrorCode

DEFAULT_AGENT_RETRIES = DEFAULTS["agent"]["tool_retries"]


_SELECTOR_SAFE_BYTES = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)


def parse_mcp_tool_selector(selector: str) -> "tuple[str, str | None] | None":
    """Parse one canonical MCP selector into its server and optional tool."""
    if not isinstance(selector, str) or not selector.startswith("mcp:"):
        return None
    parts = selector.split(":")
    if len(parts) != 3 or parts[0] != "mcp":
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "selector_component_count_invalid",
        })
    server_id = _decode_selector_component(parts[1])
    if not server_id or not server_id.strip():
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "server_id_empty",
        })
    if parts[2] == "*":
        return server_id, None
    tool_name = _decode_selector_component(parts[2])
    if not tool_name or tool_name != tool_name.strip() or _has_control(tool_name):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "tool_name_invalid",
        })
    return server_id, tool_name


def mcp_server_selector(server_id: str) -> str:
    """Return the selector for every tool from one MCP server."""
    if not isinstance(server_id, str) or not server_id.strip():
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "server_id_invalid",
        })
    return f"mcp:{_encode_selector_component(server_id)}:*"


def mcp_tool_selector(server_id: str, tool_name: str) -> str:
    """Return the selector for one exact upstream MCP tool."""
    if not isinstance(server_id, str) or not server_id.strip():
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "server_id_invalid",
        })
    if not isinstance(tool_name, str) or not tool_name:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "tool_name_empty_or_not_text",
        })
    if tool_name != tool_name.strip() or _has_control(tool_name):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "tool_name_contains_padding_or_controls",
        })
    return (
        f"mcp:{_encode_selector_component(server_id)}:"
        f"{_encode_selector_component(tool_name)}"
    )


def canonical_selectors(
    value: Sequence[str],
    *,
    field_name: str,
    mcp: bool = False,
) -> "tuple[str, ...]":
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, f"{field_name} must be an array of strings")
    selectors: set[str] = set()
    has_all = False
    for raw in value:
        if not isinstance(raw, str) or not raw or raw != raw.strip():
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, f"{field_name} contains an invalid selector")
        if raw == "*":
            has_all = True
            continue
        workspace_selector = raw in {
            "file:*",
            "file:read",
            "file:write",
            "terminal:*",
        }
        if (
            raw.startswith(("file:", "terminal:"))
            and not workspace_selector
        ):
            raise AIError(
                ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                f"{field_name} contains an unsupported selector",
            )
        if workspace_selector and not mcp:
            raise AIError(
                ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                f"{field_name} contains an invalid selector",
            )
        if not mcp and "*" in raw:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, f"{field_name} contains an invalid selector")
        selector = raw
        parsed = parse_mcp_tool_selector(raw) if mcp else None
        if parsed is not None:
            server_id, tool_name = parsed
            selector = (
                mcp_server_selector(server_id)
                if tool_name is None
                else mcp_tool_selector(server_id, tool_name)
            )
        elif raw.startswith("mcp__") or ("*" in raw and not workspace_selector):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, f"{field_name} contains an invalid selector")
        selectors.add(selector)
    ordered = tuple(sorted(selectors))
    return ("*", *ordered) if has_all else ordered


def _encode_selector_component(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "selector_component_empty_or_not_text",
        })
    try:
        payload = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "selector_component_cannot_encode_utf8",
            "exception_type": type(error).__name__,
        }) from error
    return "".join(
        chr(byte) if byte in _SELECTOR_SAFE_BYTES else f"%{byte:02X}"
        for byte in payload
    )


def _decode_selector_component(value: str) -> str:
    if not value:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "selector_component_empty",
        })
    payload = bytearray()
    index = 0
    while index < len(value):
        character = value[index]
        if character == "%":
            if index + 2 >= len(value):
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "mcp_tool_selector", "reason": "percent_escape_incomplete",
                })
            encoded = value[index + 1 : index + 3]
            if re.fullmatch(r"[0-9A-Fa-f]{2}", encoded) is None:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "mcp_tool_selector", "reason": "percent_escape_invalid",
                })
            payload.append(int(encoded, 16))
            index += 3
            continue
        try:
            encoded = character.encode("ascii")
        except UnicodeEncodeError as error:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                "phase": "mcp_tool_selector", "reason": "unescaped_non_ascii_character",
                "exception_type": type(error).__name__,
            }) from error
        if encoded[0] not in _SELECTOR_SAFE_BYTES:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                "phase": "mcp_tool_selector", "reason": "unescaped_reserved_character",
            })
        payload.extend(encoded)
        index += 1
    try:
        return payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
            "phase": "mcp_tool_selector", "reason": "selector_component_invalid_utf8",
            "exception_type": type(error).__name__,
        }) from error


def _has_control(value: str) -> bool:
    return any(unicodedata.category(character) == "Cc" for character in value)


@dataclass(frozen=True, slots=True)
class AgentUsageLimits:
    model_requests: "int | None" = None
    tool_calls: "int | None" = None
    input_tokens: "int | None" = None
    output_tokens: "int | None" = None
    total_tokens: "int | None" = None

    def __post_init__(self) -> None:
        values = (
            self.model_requests,
            self.tool_calls,
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
        )
        if all(value is None for value in values):
            raise ValueError("usage limits must define at least one limit")
        if any(value is not None and (not isinstance(value, int) or isinstance(value, bool)) for value in values):
            raise TypeError("usage limits must contain integers or None")
        if any(value is not None and value <= 0 for value in values):
            raise ValueError("usage limits must be positive integers")


_RECORD_TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")


@dataclass(frozen=True, slots=True)
class AgentRecordRef:
    """Reference to one named recording rule registered by the host."""

    id: str
    revision: int = field(default=1, kw_only=True)
    return_on: "tuple[str, ...]" = field(default=_RECORD_TERMINAL_STATUSES, kw_only=True)

    def __post_init__(self) -> None:
        validate_logical_id(self.id)
        _validate_revision(self.revision)
        values = self.return_on
        if (
            not isinstance(values, (tuple, list))
            or not values
            or any(value not in _RECORD_TERMINAL_STATUSES for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError("record return must list distinct terminal statuses")
        object.__setattr__(
            self, "return_on", tuple(status for status in _RECORD_TERMINAL_STATUSES if status in values)
        )


@dataclass(frozen=True, slots=True, eq=False)
class _AgentRecordRefs(Mapping[str, AgentRecordRef]):
    _values: Mapping[str, AgentRecordRef]

    def __getitem__(self, key: str) -> AgentRecordRef:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __deepcopy__(self, memo: dict[int, object]) -> "_AgentRecordRefs":
        # Values are immutable rule references, safe to share with a copied binding.
        return self


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Durable, runtime-independent declaration of one Agent."""

    id: str
    model: str = "default"
    system_prompt: str = ""
    instructions: "tuple[str, ...]" = ()
    allow_tools: "tuple[str, ...]" = ("*",)
    allow_skills: "tuple[str, ...]" = ("*",)
    preload_skills: "tuple[str, ...]" = field(default=(), kw_only=True)
    allow_subagents: "tuple[str, ...]" = ("*",)
    allow_capabilities: "tuple[str, ...]" = ("*",)
    usage_limits: "AgentUsageLimits | None" = None
    planning: bool = False
    thinking: ThinkingValue = None
    tool_retries: int | None = None
    output_retries: int | None = None
    description: "str | None" = None
    metadata: "Mapping[str, JsonValue]" = field(default_factory=dict)
    output_schema: "Mapping[str, JsonValue] | None" = None
    input_schema: "Mapping[str, JsonValue] | None" = field(default=None, kw_only=True)
    record: "Mapping[str, AgentRecordRef]" = field(default_factory=dict, kw_only=True)
    revision: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        validate_logical_id(self.id)
        _validate_revision(self.revision)
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("agent model must be a non-empty string")
        if not isinstance(self.system_prompt, str):
            raise TypeError("agent system_prompt must be a string")
        if isinstance(self.instructions, (str, bytes, bytearray)) or not isinstance(self.instructions, Sequence):
            raise TypeError("agent instructions must be a string array")
        instructions = tuple(self.instructions)
        if any(not isinstance(item, str) for item in instructions):
            raise TypeError("agent instructions must be strings")
        if self.usage_limits is not None and not isinstance(self.usage_limits, AgentUsageLimits):
            raise TypeError("agent usage_limits must be AgentUsageLimits or None")
        if not isinstance(self.planning, bool):
            raise TypeError("agent planning must be bool")
        if self.output_schema is not None:
            if not isinstance(self.output_schema, Mapping):
                raise TypeError("agent output_schema must be a JSON object or None")
            object.__setattr__(
                self, "output_schema", ImmutableJsonMapping(self.output_schema, allow_empty_keys=True)
            )
        if self.input_schema is not None:
            from ._schema import canonicalize_json_schema

            schema = canonicalize_json_schema(self.input_schema)
            # The tool adds task (and optionally files) at this object level.
            # Root-wide rules would then describe a different object than the child receives.
            unsupported = schema.keys() - {
                "type", "properties", "required", "additionalProperties", "$defs", "$comment",
                "$schema", "title", "description", "examples", "default",
            }
            if unsupported:
                raise ValueError(f"agent input_schema unsupported root keywords: {', '.join(sorted(unsupported))}")
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            if (
                schema.get("type") != "object"
                or not isinstance(properties, dict)
                or not isinstance(required, list)
                or any(name not in properties for name in required)
                or any(
                    re.fullmatch(r"[a-z][a-z0-9_]*", name) is None or name in {"id", "task", "files"}
                    for name in properties
                )
                or schema.get("additionalProperties", False) is not False
            ):
                raise ValueError("agent input_schema must declare named object properties without id, task or files")
            schema["additionalProperties"] = False
            object.__setattr__(self, "input_schema", ImmutableJsonMapping(schema))
        if not isinstance(self.record, Mapping):
            raise TypeError("agent record must map field names to recording rules")
        for name, rule in self.record.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("agent record field names must be non-empty strings")
            if not isinstance(rule, AgentRecordRef):
                raise TypeError("agent record rules must be AgentRecordRef values")
        object.__setattr__(self, "record", _AgentRecordRefs(MappingProxyType(dict(self.record))))
        for name, value in (
            ("tool_retries", self.tool_retries),
            ("output_retries", self.output_retries),
        ):
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"agent {name} must be an integer or None")
            if value < 0:
                raise ValueError(f"agent {name} cannot be negative")
        if self.description is not None and (
            not isinstance(self.description, str) or not 1 <= len(self.description) <= 1024
        ):
            raise ValueError("agent description must contain 1..1024 characters")
        thinking = normalize_thinking(self.thinking)
        allow_skills = canonical_selectors(self.allow_skills, field_name="allow_skills")
        preload_skills = canonical_selectors(self.preload_skills, field_name="preload_skills")
        if "*" in preload_skills:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, "preload skills must be explicit ids")
        for skill_id in preload_skills:
            validate_logical_id(skill_id)
        object.__setattr__(self, "preload_skills", preload_skills)
        allow_capabilities = canonical_selectors(
            self.allow_capabilities,
            field_name="allow_capabilities",
        )
        object.__setattr__(self, "instructions", instructions)
        object.__setattr__(self, "allow_tools", canonical_selectors(self.allow_tools, field_name="allow_tools", mcp=True))
        object.__setattr__(self, "allow_skills", allow_skills)
        object.__setattr__(self, "allow_subagents", canonical_selectors(self.allow_subagents, field_name="allow_subagents"))
        object.__setattr__(self, "allow_capabilities", allow_capabilities)
        object.__setattr__(self, "thinking", thinking)
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SkillSpec:
    id: str
    content: str
    description: "str | None" = None
    metadata: "Mapping[str, JsonValue]" = field(default_factory=dict)
    revision: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        validate_logical_id(self.id)
        _validate_revision(self.revision)
        if not isinstance(self.content, str):
            raise TypeError("skill content must be a string")
        if self.description is not None and (
            not isinstance(self.description, str) or not 1 <= len(self.description) <= 1024
        ):
            raise ValueError("skill description must contain 1..1024 characters")
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))


def _validate_revision(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("revision must be a positive integer")
    return value


def _validated_metadata(value: object) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise TypeError("spec metadata must be a mapping")
    if "linktools-revision" in value:
        raise ValueError("linktools-revision is reserved")
    normalized = normalize_json_value(dict(value))
    return ImmutableJsonMapping(normalized, allow_empty_keys=True)


@dataclass(frozen=True, slots=True)
class SubagentRef:
    """Durable logical reference to one allowed child Agent."""

    kind: Literal["agent"]
    id: str
    description: "str | None" = None
    revision: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        if self.kind != "agent":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_spec_contract", "reason": "agent_kind_mismatch"},
            )
        try:
            validate_logical_id(self.id)
            _validate_revision(self.revision)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_spec_contract", "reason": "agent_identity_or_revision_invalid"},
            ) from error
        if self.description is not None and (
            not isinstance(self.description, str) or not 1 <= len(self.description) <= 1024
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_spec_contract", "reason": "agent_description_invalid"},
            )

    def to_payload(self) -> "dict[str, object]":
        payload: dict[str, object] = {
            "kind": "agent",
            "id": self.id,
            "revision": self.revision,
        }
        if self.description is not None:
            payload["description"] = self.description
        return payload

    @classmethod
    def from_payload(cls, value: object) -> "SubagentRef":
        if (
            not isinstance(value, Mapping)
            or not {"kind", "id"}.issubset(value)
            or value.get("kind") != "agent"
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_spec_contract", "reason": "agent_envelope_invalid"},
            )
        identity = value.get("id")
        description = value.get("description")
        revision = value.get("revision", 1)
        try:
            return cls(
                "agent",
                identity,
                description,
                revision=revision,
            )
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_spec_contract", "reason": "agent_fields_invalid"},
            ) from error


@dataclass(frozen=True, slots=True)
class MCPServerSpec:
    id: str
    command: "str | None" = field(default=None, repr=False, compare=False)
    args: "tuple[str, ...]" = ()
    resource: "AssetKey | None" = None
    transport: "Literal[\"stdio\", \"streamable-http\", \"sse\"]" = field(
        default="stdio",
        kw_only=True,
    )
    url: "str | None" = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    env: "Mapping[str, str]" = field(
        default_factory=dict,
        kw_only=True,
        repr=False,
        compare=False,
    )
    headers: "Mapping[str, str]" = field(
        default_factory=dict,
        kw_only=True,
        repr=False,
        compare=False,
    )
    init_timeout: "float | None" = field(default=None, kw_only=True, compare=False)
    read_timeout: "float | None" = field(default=None, kw_only=True, compare=False)
    revision: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        _validate_revision(self.revision)
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("MCP server id must be non-empty")
        if not isinstance(self.transport, str) or self.transport not in {
            "stdio", "streamable-http", "sse"
        }:
            raise ValueError("MCP server transport is invalid")
        for name, value in (
            ("init_timeout", self.init_timeout),
            ("read_timeout", self.read_timeout),
        ):
            if value is None:
                continue
            message = f"MCP {name} must be finite positive seconds or None"
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(message)
            try:
                finite = math.isfinite(value)
            except OverflowError:
                raise ValueError(message) from None
            if not finite or value <= 0:
                raise ValueError(message)
        if isinstance(self.args, (str, bytes, bytearray)) or not isinstance(
            self.args,
            Sequence,
        ):
            raise TypeError("MCP server args must be a string sequence")
        args = tuple(self.args)
        if any(not isinstance(item, str) for item in args):
            raise TypeError("MCP server args must be strings")
        env = _validated_string_mapping(self.env, "env")
        headers = _validated_string_mapping(self.headers, "headers")
        if self.transport == "stdio":
            if not isinstance(self.command, str) or not self.command.strip():
                raise ValueError("MCP stdio command must be non-empty")
            if self.url is not None or headers:
                raise ValueError("MCP stdio transport cannot define remote connection fields")
        else:
            if self.command is not None or args or env or self.resource is not None:
                raise ValueError("MCP remote transport cannot define stdio fields")
            if not isinstance(self.url, str) or not self.url.strip():
                raise ValueError("MCP remote URL must be non-empty")
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("MCP remote URL must be absolute HTTP(S)")
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "env", env)
        object.__setattr__(self, "headers", headers)
        if self.resource is not None and not isinstance(self.resource, AssetKey):
            raise TypeError("MCP resource must be an AssetKey")


def _validated_string_mapping(value: object, field_name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"MCP {field_name} must be a string mapping")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key or not isinstance(item, str):
            raise TypeError(f"MCP {field_name} must be a string mapping")
        result[key] = item
    return MappingProxyType(result)


__all__ = [
    "DEFAULT_AGENT_RETRIES",
    "AgentRecordRef",
    "AgentSpec",
    "AgentUsageLimits",
    "MCPServerSpec",
    "SkillSpec",
    "SubagentRef",
    "ThinkingEffort",
    "ThinkingValue",
    "canonical_selectors",
    "mcp_server_selector",
    "mcp_tool_selector",
    "normalize_thinking",
    "parse_mcp_tool_selector",
]
