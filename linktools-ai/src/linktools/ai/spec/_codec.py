#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Versioned codecs for durable declaration DTOs."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Protocol, TypeVar

import yaml

from ..core import ImmutableJsonMapping, JsonValue, normalize_json_value
from ..errors import AIError, ErrorCode
from ..asset import AssetKey, AssetVersionRef
from ._contract import AgentRecordRef, AgentSpec, AgentUsageLimits, MCPServerSpec, SkillSpec, normalize_thinking

SpecT = TypeVar("SpecT")
_USAGE_LIMIT_FIELDS = (
    "model_requests",
    "tool_calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)


class SpecCodec(Protocol[SpecT]):
    def encode(self, value: SpecT) -> bytes: ...
    def decode(self, data: bytes) -> SpecT: ...


class AgentSpecCodec:
    def to_contract_payload(self, value: AgentSpec) -> "dict[str, JsonValue]":
        """Return the canonical resolved Agent declaration payload."""
        if not isinstance(value, AgentSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "agent spec is invalid")
        payload: dict[str, JsonValue] = {
            "version": 1,
            "id": value.id,
            "revision": value.revision,
            "model": value.model,
            "system_prompt": value.system_prompt,
            "instructions": list(value.instructions),
            "allow_tools": list(value.allow_tools),
            "allow_skills": list(value.allow_skills),
            "allow_subagents": list(value.allow_subagents),
            "allow_capabilities": list(value.allow_capabilities),
            "usage_limits": None
            if value.usage_limits is None
            else {
                "model_requests": value.usage_limits.model_requests,
                "tool_calls": value.usage_limits.tool_calls,
                "input_tokens": value.usage_limits.input_tokens,
                "output_tokens": value.usage_limits.output_tokens,
                "total_tokens": value.usage_limits.total_tokens,
            },
            "planning": value.planning,
            "thinking": value.thinking,
            "tool_retries": value.tool_retries,
            "output_retries": value.output_retries,
            "output_schema": None if value.output_schema is None else dict(value.output_schema),
        }
        if value.input_schema is not None:
            payload["input_schema"] = dict(value.input_schema)
        if value.preload_skills:
            payload["preload_skills"] = list(value.preload_skills)
        if value.record:
            payload["record"] = _encode_agent_record(value.record)
        return payload

    def to_wire_payload(self, value: AgentSpec) -> "dict[str, JsonValue]":
        payload = self.to_contract_payload(value)
        if value.description is not None:
            payload["description"] = value.description
        if value.metadata:
            payload["metadata"] = dict(value.metadata)
        return payload

    def from_payload(self, raw: Mapping[str, object]) -> AgentSpec:
        _require_v1(raw)
        identity = raw.get("id")
        revision = _decode_revision(raw)
        model = raw.get("model", "default")
        system_prompt = raw.get("system_prompt", "")
        instructions = raw.get("instructions", [])
        allow_tools = raw.get("allow_tools", ["*"])
        allow_skills = raw.get("allow_skills", ["*"])
        preload_skills = raw.get("preload_skills", [])
        allow_subagents = raw.get("allow_subagents", ["*"])
        allow_capabilities = raw.get("allow_capabilities", ["*"])
        planning = raw.get("planning", False)
        thinking = raw.get("thinking")
        tool_retries = raw.get("tool_retries")
        output_retries = raw.get("output_retries")
        description = raw.get("description")
        metadata = raw.get("metadata", {})
        if not isinstance(identity, str) or not identity.strip():
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "agent id must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "agent model must be a non-empty string")
        if not isinstance(system_prompt, str):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "system_prompt must be a string")
        if not isinstance(instructions, list) or any(not isinstance(item, str) for item in instructions):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "instructions must be a string array")
        for name, value in (
            ("allow_tools", allow_tools),
            ("allow_skills", allow_skills),
            ("preload_skills", preload_skills),
            ("allow_subagents", allow_subagents),
            ("allow_capabilities", allow_capabilities),
        ):
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, f"{name} must be a string array")
        if not isinstance(planning, bool):
            raise AIError(
                ErrorCode.OUTPUT_CONTRACT_INVALID,
                "planning must be bool",
            )
        for name, value in (
            ("tool_retries", tool_retries),
            ("output_retries", output_retries),
        ):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise AIError(
                    ErrorCode.OUTPUT_CONTRACT_INVALID,
                    f"{name} must be a non-negative integer or None",
                )
        if description is not None and (
            not isinstance(description, str) or not 1 <= len(description) <= 1024
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "description must contain 1..1024 characters")
        record = _decode_agent_record(raw.get("record", {}))
        try:
            normalized_thinking = normalize_thinking(thinking)
            return AgentSpec(
                id=identity,
                model=model,
                system_prompt=system_prompt,
                instructions=tuple(instructions),
                allow_tools=tuple(allow_tools),
                allow_skills=tuple(allow_skills),
                preload_skills=tuple(preload_skills),
                allow_subagents=tuple(allow_subagents),
                allow_capabilities=tuple(allow_capabilities),
                usage_limits=_decode_usage_limits(raw.get("usage_limits")),
                planning=planning,
                thinking=normalized_thinking,
                tool_retries=tool_retries,
                output_retries=output_retries,
                output_schema=raw.get("output_schema"),
                input_schema=raw.get("input_schema"),
                record=record,
                description=description,
                metadata=metadata,
                revision=revision,
            )
        except AIError as error:
            if error.code in {ErrorCode.STORAGE_INTEGRITY_ERROR, ErrorCode.STORAGE_VERSION_UNSUPPORTED}:
                raise
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "agent spec is invalid") from error
        except (TypeError, ValueError, UnicodeError) as error:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "agent spec is invalid") from error

    def encode(self, value: AgentSpec) -> bytes:
        return _encode(self.to_wire_payload(value))

    def decode(self, data: bytes) -> AgentSpec:
        return self.from_payload(_decode(data))


def _encode_agent_record(record: Mapping[str, AgentRecordRef]) -> dict[str, JsonValue]:
    return {
        name: {"id": rule.id, "revision": rule.revision, "return": list(rule.return_on)}
        for name, rule in record.items()
    }


def _decode_agent_record(value: object) -> dict[str, AgentRecordRef]:
    if not isinstance(value, Mapping):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "record must map field names to recording rules")
    record: dict[str, AgentRecordRef] = {}
    for name, raw in value.items():
        if not isinstance(name, str) or not name.strip():
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "record field names must be non-empty strings")
        if not isinstance(raw, Mapping) or not {"id"} <= raw.keys() <= {"id", "revision", "return"}:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "each record rule needs an id, with optional revision and return")
        try:
            reference = dict(raw)
            if "return" in reference:
                outcomes = reference.pop("return")
                reference["return_on"] = (outcomes,) if isinstance(outcomes, str) else outcomes
            record[name] = AgentRecordRef(**reference)
        except (TypeError, ValueError) as error:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "record rule id, revision or return is invalid") from error
    return record


class SkillSpecCodec:
    def model_content(self, value: SkillSpec) -> str:
        """Return the Skill content used by durable semantics."""
        if not isinstance(value, SkillSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid")
        return _skill_model_content(value.content)

    def instruction_text(self, value: SkillSpec) -> str:
        """Return model instructions without duplicated declaration fields."""
        if not isinstance(value, SkillSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid")
        try:
            lines, closing = _split_skill_markdown(value.content)
            frontmatter = _parse_skill_frontmatter("".join(lines[1:closing]))
        except (AIError, yaml.YAMLError, TypeError, ValueError):
            return value.content
        body = "".join(lines[closing + 1:]).lstrip("\r\n")
        extensions = {key: item for key, item in frontmatter.items() if key not in {"id", "name", "description", "metadata"}}
        if not extensions:
            return body
        header = yaml.safe_dump(extensions, allow_unicode=True, sort_keys=False, default_flow_style=False)
        return f"---\n{header}---\n{body}"

    def to_contract_payload(self, value: SkillSpec) -> "dict[str, JsonValue]":
        """Return the canonical resolved Skill declaration payload."""
        if not isinstance(value, SkillSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid")
        payload: dict[str, JsonValue] = {
            "version": 1,
            "id": value.id,
            "revision": value.revision,
            "content": self.model_content(value),
        }
        if value.description is not None:
            payload["description"] = value.description
        return payload

    def to_wire_payload(self, value: SkillSpec) -> "dict[str, JsonValue]":
        if not isinstance(value, SkillSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid")
        payload: dict[str, JsonValue] = {
            "version": 1,
            "id": value.id,
            "revision": value.revision,
            "content": value.content,
        }
        if value.description is not None:
            payload["description"] = value.description
        if value.metadata:
            payload["metadata"] = dict(value.metadata)
        return payload

    def from_payload(self, raw: Mapping[str, object]) -> SkillSpec:
        _require_v1(raw)
        identity = raw.get("id")
        revision = _decode_revision(raw)
        content = raw.get("content")
        if not isinstance(identity, str) or not identity.strip() or not isinstance(content, str):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid")
        description = raw.get("description")
        metadata = raw.get("metadata", {})
        if description is not None and (
            not isinstance(description, str) or not 1 <= len(description) <= 1024
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill description must contain 1..1024 characters")
        try:
            return SkillSpec(
                identity,
                content,
                description,
                metadata,
                revision=revision,
            )
        except (TypeError, ValueError, UnicodeError) as error:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "skill spec is invalid") from error

    def encode(self, value: SkillSpec) -> bytes:
        return _encode(self.to_wire_payload(value))

    def decode(self, data: bytes) -> SkillSpec:
        return self.from_payload(_decode(data))


def _skill_model_content(content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("skill content must be a string")
    try:
        lines, closing = _split_skill_markdown(content)
        header = "".join(lines[1:closing])
        frontmatter = _parse_skill_frontmatter(header)
        node = yaml.compose(header, Loader=_StrictSafeLoader)
    except (AIError, yaml.YAMLError, TypeError, ValueError):
        return content
    if not isinstance(node, yaml.nodes.MappingNode):
        return content
    if not node.flow_style:
        if "metadata" not in frontmatter:
            return content
        for index, (key_node, _value_node) in enumerate(node.value):
            if (
                isinstance(key_node, yaml.nodes.ScalarNode)
                and key_node.tag == "tag:yaml.org,2002:str"
                and key_node.value == "metadata"
            ):
                start = key_node.start_mark.line
                end = (
                    node.value[index + 1][0].start_mark.line
                    if index + 1 < len(node.value)
                    else closing - 1
                )
                return "".join(lines[: start + 1] + lines[end + 1 :])
        return content
    frontmatter.pop("metadata", None)
    encoded = yaml.safe_dump(
        frontmatter,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=True,
    )
    return f"---\n{encoded}---\n{''.join(lines[closing + 1:])}"


class MCPServerSpecCodec:
    def to_wire_payload(self, value: MCPServerSpec) -> "dict[str, JsonValue]":
        """Return the complete declaration wire payload, including connection data."""
        if not isinstance(value, MCPServerSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "MCP server spec is invalid")
        payload: dict[str, JsonValue] = {
            "version": 1,
            "id": value.id,
            "revision": value.revision,
            "transport": value.transport,
        }
        if value.transport == "stdio":
            payload["command"] = value.command
            if value.args:
                payload["args"] = list(value.args)
            if value.env:
                payload["env"] = dict(value.env)
            if value.resource is not None:
                payload["resource"] = {"kind": value.resource.kind, "id": value.resource.id}
        else:
            payload["url"] = value.url
            if value.headers:
                payload["headers"] = dict(value.headers)
        if value.init_timeout is not None:
            payload["init_timeout"] = value.init_timeout
        if value.read_timeout is not None:
            payload["read_timeout"] = value.read_timeout
        return payload

    def to_contract_payload(self, value: MCPServerSpec) -> "dict[str, JsonValue]":
        """Return connection-free semantic MCP behavior for durable bindings."""
        if not isinstance(value, MCPServerSpec):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "MCP server spec is invalid")
        payload: dict[str, JsonValue] = {
            "version": 1,
            "id": value.id,
            "revision": value.revision,
            "transport": value.transport,
        }
        if value.args:
            payload["args"] = list(value.args)
        if value.resource is not None:
            payload["resource"] = {"kind": value.resource.kind, "id": value.resource.id}
        return payload

    def normalize_execution_policy(self, value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """Validate the execution policy without retaining connection configuration."""
        return _execution_policy_payload(value)

    def to_binding_payload(
        self,
        value: MCPServerSpec,
        resource_versions: "Sequence[AssetVersionRef] | None",
        *,
        asset_source_id: "str | None" = None,
        execution_policy: "Mapping[str, JsonValue] | None" = None,
    ) -> "dict[str, JsonValue]":
        payload = self.to_contract_payload(value)
        if execution_policy is not None:
            payload["execution_policy"] = _execution_policy_payload(execution_policy)
        if value.resource is None:
            if resource_versions is not None or asset_source_id is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "mcp_binding_codec", "reason": "resource_metadata_without_resource"},
                )
            return payload
        if resource_versions is None or any(
            not isinstance(item, AssetVersionRef) for item in resource_versions
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_version_references_invalid"},
            )
        versions = tuple(sorted(resource_versions, key=lambda item: (item.key.kind, item.key.id)))
        if len({item.key for item in versions}) != len(versions):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_version_keys_duplicate"},
            )
        if not isinstance(asset_source_id, str) or not asset_source_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "asset_source_id_missing"},
            )
        payload["resource_versions"] = [item.to_payload() for item in versions]
        payload["asset_source_id"] = asset_source_id
        return payload

    def from_payload(self, raw: Mapping[str, object]) -> MCPServerSpec:
        _require_v1(raw)
        if any(key in raw for key in ("resource_versions", "asset_source_id", "execution_policy")):
            raise AIError(
                ErrorCode.OUTPUT_CONTRACT_INVALID,
                "MCP binding fields are Runtime-owned",
            )
        return _decode_mcp_wire_server(raw)

    def decode_binding_payload(
        self,
        raw: Mapping[str, object],
        *,
        declaration: MCPServerSpec,
    ) -> "tuple[AssetVersionRef, ...] | None":
        semantic, resource_versions = _decode_mcp_binding_contract(raw)
        if semantic["id"] != declaration.id or semantic["revision"] != declaration.revision:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "binding_declaration_identity_mismatch"},
            )
        return resource_versions

    def encode(self, value: MCPServerSpec) -> bytes:
        return _encode(self.to_wire_payload(value))

    def decode(self, data: bytes) -> MCPServerSpec:
        return self.from_payload(_decode(data))


def _decode_mcp_wire_server(raw: Mapping[str, object]) -> MCPServerSpec:
    identity = raw.get("id")
    revision = _decode_revision(raw)
    transport = raw.get("transport")
    if (
        not isinstance(identity, str)
        or not identity.strip()
        or not isinstance(transport, str)
        or transport not in {"stdio", "streamable-http", "sse"}
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)

    if "type" in raw:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    try:
        if transport == "stdio":
            if "url" in raw or "headers" in raw:
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            command = raw.get("command")
            args = raw.get("args", [])
            env = raw.get("env", {})
            resource = _decode_asset_key(raw.get("resource"))
            if not isinstance(command, str) or not command.strip():
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            if not isinstance(args, list) or any(
                not isinstance(item, str) for item in args
            ):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            if not isinstance(env, Mapping) or any(
                not isinstance(key, str)
                or not key
                or not isinstance(value, str)
                for key, value in env.items()
            ):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
            return MCPServerSpec(
                identity,
                command,
                tuple(args),
                resource,
                transport="stdio",
                env=dict(env),
                init_timeout=raw.get("init_timeout"),
                read_timeout=raw.get("read_timeout"),
                revision=revision,
            )

        if any(key in raw for key in ("command", "args", "env", "resource")):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
        url = raw.get("url")
        headers = raw.get("headers", {})
        if not isinstance(url, str) or not url.strip():
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
        if not isinstance(headers, Mapping) or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            for key, value in headers.items()
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
        return MCPServerSpec(
            identity,
            transport=transport,
            url=url,
            headers=dict(headers),
            init_timeout=raw.get("init_timeout"),
            read_timeout=raw.get("read_timeout"),
            revision=revision,
        )
    except AIError:
        raise
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error


def _decode_mcp_binding_contract(
    raw: Mapping[str, object],
) -> "tuple[dict[str, JsonValue], tuple[AssetVersionRef, ...] | None]":
    _require_v1(raw)
    if any(
        key in raw
        for key in ("command", "url", "env", "headers", "init_timeout", "read_timeout")
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "connection_parameters_in_binding_payload"},
        )
    identity = raw.get("id")
    revision = _decode_revision(raw)
    transport = raw.get("transport")
    args = raw.get("args", [])
    resource = _decode_asset_key(raw.get("resource"))
    if (
        not isinstance(identity, str)
        or not identity.strip()
        or not isinstance(transport, str)
        or transport not in {"stdio", "streamable-http", "sse"}
        or not isinstance(args, list)
        or any(not isinstance(item, str) for item in args)
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "binding_identity_transport_or_arguments_invalid"},
        )
    if transport != "stdio" and (args or resource is not None):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "network_transport_has_stdio_resource_or_arguments"},
        )
    semantic: dict[str, JsonValue] = {
        "version": 1,
        "id": identity,
        "revision": revision,
        "transport": transport,
    }
    if args:
        semantic["args"] = list(args)
    if resource is not None:
        semantic["resource"] = {"kind": resource.kind, "id": resource.id}

    resource_versions: tuple[AssetVersionRef, ...] | None = None
    has_resource_versions = "resource_versions" in raw
    raw_versions = raw.get("resource_versions")
    if has_resource_versions:
        if not isinstance(raw_versions, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_versions_not_array"},
            )
        try:
            parsed = tuple(AssetVersionRef.from_payload(item) for item in raw_versions)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_version_reference_invalid"},
            ) from error
        keys = tuple(item.key for item in parsed)
        if len(keys) != len(set(keys)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_version_keys_duplicate"},
            )
        resource_versions = tuple(sorted(parsed, key=lambda item: (item.key.kind, item.key.id)))
    asset_source_id = raw.get("asset_source_id")
    if resource is None:
        if has_resource_versions or "asset_source_id" in raw:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "resource_metadata_without_resource"},
            )
    elif (
        not has_resource_versions
        or resource_versions is None
        or not isinstance(asset_source_id, str)
        or not asset_source_id
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "resource_versions_or_asset_source_missing"},
        )
    if "execution_policy" in raw:
        _execution_policy_payload(raw["execution_policy"])
    return semantic, resource_versions


def _encode(value: "dict[str, object]") -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _execution_policy_payload(value: object) -> dict[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "execution_policy_not_object"},
        )
    policy = dict(value)
    boundary = policy.get("boundary")
    version = policy.get("version")
    if (
        not isinstance(boundary, str)
        or type(version) is not int
        or version != 1
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "execution_policy_boundary_or_version_invalid"},
        )
    tool_effect_policy = policy.pop("tool_effect_policy", None)
    if "tool_effect_policy" in value and (
        not isinstance(tool_effect_policy, str)
        or tool_effect_policy not in {"replay_safe", "non_replay_safe"}
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "tool_effect_policy_invalid"},
        )
    tool_policy = {} if tool_effect_policy is None else {"tool_effect_policy": tool_effect_policy}
    cwd = policy.pop("cwd", None)
    if cwd is not None and (cwd != "resource" or boundary == "host-network"):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "execution_policy_cwd_incompatible"},
        )
    if "cwd" in value and cwd is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "explicit_cwd_missing"},
        )
    cwd_policy = {} if cwd is None else {"cwd": cwd}
    if boundary in {"host-stdio", "host-network"}:
        expected = {"version": 1, "boundary": boundary}
        if policy != expected:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "mcp_binding_codec", "reason": "host_execution_policy_mismatch"},
            )
        return {**expected, **cwd_policy, **tool_policy}
    expected = {
        "version",
        "boundary",
        "workspace_access",
        "hidden_paths",
        "network",
    }
    workspace_access = policy.get("workspace_access")
    hidden_paths = policy.get("hidden_paths")
    if (
        set(policy) != expected
        or boundary != "workspace-stdio"
        or not isinstance(workspace_access, str)
        or workspace_access not in {"read", "read_write", "none"}
        or policy.get("network") != "isolated"
        or not isinstance(hidden_paths, list)
        or any(not isinstance(path, str) or not path for path in hidden_paths)
        or hidden_paths != sorted(set(hidden_paths))
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_binding_codec", "reason": "workspace_execution_policy_invalid"},
        )
    return {
        "version": 1,
        "boundary": "workspace-stdio",
        "workspace_access": workspace_access,
        "hidden_paths": list(hidden_paths),
        "network": "isolated",
        **cwd_policy,
        **tool_policy,
    }


def _decode_asset_key(value: object) -> AssetKey | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "MCP resource is invalid")
    kind = value.get("kind")
    identity = value.get("id")
    if not isinstance(kind, str) or not isinstance(identity, str):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "MCP resource is invalid")
    try:
        return AssetKey(kind, identity)
    except ValueError as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "MCP resource is invalid") from error


def _decode(data: bytes) -> "dict[str, object]":
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "spec_codec", "reason": "specification_json_invalid"},
        ) from error
    if not isinstance(value, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "spec_codec", "reason": "specification_not_object"},
        )
    return value


def decode_author_json_mapping(data: bytes) -> dict[str, object]:
    """Decode an author JSON object while rejecting duplicate keys."""
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_strict_json_mapping,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error
    if not isinstance(value, dict):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    return value


def decode_author_yaml_mapping(data: bytes) -> dict[str, object]:
    """Decode finite JSON-shaped author YAML while rejecting duplicate and merge keys."""
    try:
        text = data.decode("utf-8", errors="strict")
        value = yaml.load(text, Loader=_StrictSafeLoader)
        normalized = normalize_json_value(value)
    except AIError:
        raise
    except (UnicodeDecodeError, yaml.YAMLError, TypeError, ValueError) as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error
    if not isinstance(normalized, dict):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    return normalized


def _strict_json_mapping(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"unsupported JSON constant: {value}")


def _require_version(raw: Mapping[str, object], supported: set[int]) -> int:
    version = raw.get("version")
    if version is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "spec_codec", "reason": "specification_version_missing"},
        )
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "spec_codec", "reason": "specification_version_invalid"},
        )
    if version not in supported:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    return version


def _require_v1(raw: Mapping[str, object]) -> None:
    _require_version(raw, {1})


def _decode_revision(raw: Mapping[str, object]) -> int:
    value = raw.get("revision", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AIError(
            ErrorCode.OUTPUT_CONTRACT_INVALID,
            "revision must be a positive integer",
        )
    return value


def _decode_usage_limits(value: object) -> "AgentUsageLimits | None":
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "usage_limits must be an object or null")
    if any(not isinstance(name, str) for name in value):
        raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "usage_limits field name is invalid")
    kwargs = {name: value[name] for name in _USAGE_LIMIT_FIELDS if name in value}
    try:
        return AgentUsageLimits(**kwargs)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, "usage_limits values are invalid") from error


_SKILL_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class _StrictSafeLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: _StrictSafeLoader, node: yaml.nodes.MappingNode, deep: bool = False) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise ValueError("YAML merge keys are not supported")
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError("duplicate YAML key")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _skill_revision(value: object) -> int:
    if isinstance(value, bool):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    if isinstance(value, int):
        revision = value
    elif isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value) is not None:
        revision = int(value)
    else:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    if revision < 1:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    return revision


def _parse_skill_markdown(content: str) -> dict[str, object]:
    lines, closing = _split_skill_markdown(content)
    return _parse_skill_frontmatter("".join(lines[1:closing]))


def _split_skill_markdown(content: str) -> tuple[list[str], int]:
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    closing = next((index for index, line in enumerate(lines[1:], 1) if line.rstrip("\r\n") == "---"), None)
    if closing is None:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    return lines, closing


def _parse_skill_frontmatter(header: str) -> dict[str, object]:
    raw = yaml.load(header, Loader=_StrictSafeLoader)
    if not isinstance(raw, Mapping):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    frontmatter = dict(raw)
    name = frontmatter.get("name")
    description = frontmatter.get("description")
    if not isinstance(name, str) or not 1 <= len(name) <= 64 or _SKILL_NAME.fullmatch(name) is None:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    if not isinstance(description, str) or not 1 <= len(description) <= 1024:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
    if "metadata" in frontmatter:
        metadata = frontmatter["metadata"]
        if not isinstance(metadata, Mapping):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID)
        _skill_revision(metadata.get("linktools-revision", 1))
        try:
            normalized = normalize_json_value(dict(metadata))
            frontmatter["metadata"] = dict(
                ImmutableJsonMapping(
                    normalized,
                    allow_empty_keys=True,
                )
            )
        except (TypeError, ValueError, UnicodeError) as error:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error
    return frontmatter


__all__ = [
    "AgentSpecCodec",
    "MCPServerSpecCodec",
    "SkillSpecCodec",
    "SpecCodec",
]
