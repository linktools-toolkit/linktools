#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stable model-visible MCP naming projections."""

from ..core import canonical_sha256
from ..errors import AIError
from ._contract import mcp_tool_selector, parse_mcp_tool_selector


def mcp_server_name_token(server_id: str) -> str:
    """Return the model-name token for an admitted logical MCP server ID."""
    return canonical_sha256(
        {
            "version": 1,
            "kind": "mcp-server-name",
            "server_id": server_id,
        }
    )[:24]


def mcp_model_tool_name(server_id: str, tool_name: str) -> str:
    """Return the stable model-facing alias for an MCP tool."""
    mcp_tool_selector(server_id, tool_name)
    server_token = mcp_server_name_token(server_id)
    tool_token = canonical_sha256(
        {
            "version": 1,
            "kind": "mcp-tool-name",
            "server_id": server_id,
            "tool_name": tool_name,
        }
    )[:24]
    return f"mcp__{server_token}__{tool_token}"


def mcp_model_tool_identity(tool_name: str | None, selector: object) -> dict[str, str] | None:
    """Project a declared selector only when it belongs to the captured alias."""
    if not isinstance(selector, str) or tool_name is None or not tool_name.startswith("mcp__"):
        return None
    try:
        identity = parse_mcp_tool_selector(selector)
        if identity is not None:
            server_id, upstream_name = identity
            if upstream_name is not None and mcp_model_tool_name(server_id, upstream_name) == tool_name:
                return {"server_id": server_id, "tool_name": upstream_name}
    except AIError:
        # Optional display metadata must not make existing history unreadable.
        return None
    return None


__all__ = ["mcp_model_tool_identity", "mcp_model_tool_name", "mcp_server_name_token"]
