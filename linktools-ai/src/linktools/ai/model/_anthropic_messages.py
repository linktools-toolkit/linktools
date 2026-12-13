#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble native Anthropic Messages once from runtime message parts."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    BinaryContent, CachePoint, CompactionPart, DocumentUrl, ImageUrl, ModelMessage, ModelRequest,
    FinishReason, ModelResponse, ModelResponsePart, RetryPromptPart, SystemPromptPart, TextPart, ThinkingPart, ToolCallPart,
    ToolReturnPart, UserPromptPart,
)

from pydantic_ai.usage import RequestUsage

if TYPE_CHECKING:
    from anthropic.types.beta import BetaCompactionBlock, BetaMessage, BetaRedactedThinkingBlock, BetaThinkingBlock


# These are ownership names, not a serializer or an extension allowlist. Unified
# thinking/cache remain SDK fallbacks; only explicit native controls own these objects.
ANTHROPIC_REQUEST_SETTING_FIELDS = {
    "max_tokens": "max_tokens", "temperature": "temperature", "top_p": "top_p",
    "top_k": "top_k", "stop_sequences": "stop_sequences",
    "service_tier": "service_tier", "anthropic_service_tier": "service_tier",
    "anthropic_metadata": "metadata", "anthropic_thinking": "thinking",
    "anthropic_effort": "output_config", "anthropic_task_budget": "output_config",
    "anthropic_speed": "speed",
    "anthropic_cache": "cache_control", "anthropic_cache_diagnostics": "diagnostics",
}
ANTHROPIC_REQUEST_FIELDS = (
    "model", "messages", "system", "tools", "tool_choice", "mcp_servers", "stream",
    "container", "context_management",
)



@dataclass(frozen=True, slots=True)
class AnthropicMessages:
    """Request fields owned by the Anthropic protocol."""

    messages: list[dict[str, Any]]
    system: list[dict[str, str]]


def _content_block(item: object) -> dict[str, Any]:
    if isinstance(item, str):
        return {"type": "text", "text": item}
    if isinstance(item, BinaryContent):
        data = {"type": "base64", "media_type": item.media_type, "data": item.base64}
        if item.media_type.startswith("image/"):
            return {"type": "image", "source": data}
        if item.media_type == "application/pdf":
            return {"type": "document", "source": data}
    if isinstance(item, (ImageUrl, DocumentUrl)) and not item.force_download:
        if isinstance(item, ImageUrl) or item.media_type == "application/pdf":
            return {"type": "image" if isinstance(item, ImageUrl) else "document",
                    "source": {"type": "url", "url": item.url}}
    raise UserError(f"Unsupported Anthropic message content: {type(item).__name__}")


def _request_blocks(request: ModelRequest, system: list[dict[str, str]]) -> list[dict[str, Any]]:
    blocks = []
    for part in request.parts:
        if isinstance(part, SystemPromptPart):
            system.append({"type": "text", "text": part.content})
        elif isinstance(part, UserPromptPart):
            items = [part.content] if isinstance(part.content, str) else part.content
            for item in items:
                if isinstance(item, CachePoint):
                    if not blocks:
                        raise UserError("An Anthropic cache point needs a preceding content block")
                    blocks[-1]["cache_control"] = {"type": "ephemeral", "ttl": item.ttl}
                else:
                    blocks.append(_content_block(item))
        elif isinstance(part, ToolReturnPart):
            blocks.append({"type": "tool_result", "tool_use_id": part.tool_call_id,
                           "content": [_content_block(item) for item in part.content_items(
                               mode="str", wrap_if_error=False)],
                           "is_error": part.outcome in {"failed", "retried"}})
        elif isinstance(part, RetryPromptPart) and part.tool_name is not None:
            blocks.append({"type": "tool_result", "tool_use_id": part.tool_call_id,
                           "content": part.model_response(), "is_error": True})
        else:
            raise UserError(f"Unsupported Anthropic request part: {part.part_kind}")
    return blocks


def _matches_route(reply: ModelResponse, *, route: str, endpoint: str, model: str) -> bool:
    return (
        reply.provider_name == "anthropic" and reply.provider_url == endpoint
        and (reply.provider_details or {}).get("linktools.anthropic_route") == [route, model]
    )


def _assistant_blocks(reply: ModelResponse, *, same_route: bool) -> list[dict[str, Any]]:
    blocks = []
    for part in reply.parts:
        if isinstance(part, TextPart):
            if part.content:
                blocks.append({"type": "text", "text": part.content})
        elif isinstance(part, ToolCallPart):
            blocks.append({"type": "tool_use", "id": part.tool_call_id, "name": part.tool_name,
                           "input": part.args_as_dict()})
        elif isinstance(part, ThinkingPart):
            if not same_route or part.provider_name != "anthropic":
                raise UserError("Cannot replay Anthropic thinking without matching route provenance")
            if part.id == "redacted_thinking":
                if not part.signature:
                    raise UserError("Anthropic redacted thinking data is missing")
                blocks.append({"type": "redacted_thinking", "data": part.signature})
            else:
                if part.signature is None:
                    raise UserError("Anthropic thinking signature field is missing")
                blocks.append({"type": "thinking", "thinking": part.content, "signature": part.signature})
        elif isinstance(part, CompactionPart):
            if not same_route or part.provider_name != "anthropic":
                raise UserError("Cannot replay Anthropic compaction without matching route provenance")
            details = part.provider_details or {}
            blocks.append({"type": "compaction", "content": part.content,
                           **{field: details[field] for field in ("encrypted_content", "signature")
                              if field in details}})
        else:
            raise UserError(f"Unsupported Anthropic assistant part: {part.part_kind}")
    return blocks


def assemble_anthropic_messages(
    history: Sequence[ModelMessage], *, route: str, endpoint: str, model: str,
    current_instructions: Sequence[str] | None = None,
) -> AnthropicMessages:
    """Keep native thinking in assistant content and receipts immediately after their tool calls."""
    messages: list[dict[str, Any]] = []
    system: list[dict[str, str]] = []
    instructions = None
    boundary: tuple[int, int] | None = None
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if not isinstance(message, ModelResponse) or not _matches_route(
            message, route=route, endpoint=endpoint, model=model,
        ):
            continue
        for offset in range(len(message.parts) - 1, -1, -1):
            part = message.parts[offset]
            if (isinstance(part, CompactionPart) and part.provider_name == "anthropic"
                    and (part.content or (part.provider_details or {}).get("encrypted_content"))):
                boundary = (index, offset)
                break
        if boundary is not None:
            break
    if boundary is not None:
        index, offset = boundary
        preceding = [item for item in history[:index] if isinstance(item, ModelRequest)]
        if preceding:
            # Retain standing system text, not directives in summarized user history.
            for part in preceding[0].parts:
                if not isinstance(part, SystemPromptPart):
                    break
                system.append({"type": "text", "text": part.content})
            instructions = next((item.instructions for item in reversed(preceding)
                                 if item.instructions is not None), None)
        compacted = history[index]
        assert isinstance(compacted, ModelResponse)
        history = [replace(compacted, parts=compacted.parts[offset:]), *history[index + 1:]]

    for message in history:
        if isinstance(message, ModelRequest):
            if message.instructions is not None:
                instructions = message.instructions
            role = "user"
            blocks = _request_blocks(message, system)
        else:
            role = "assistant"
            blocks = _assistant_blocks(message, same_route=_matches_route(
                message, route=route, endpoint=endpoint, model=model,
            ))
        if not blocks:
            continue
        if messages and messages[-1]["role"] == role == "user":
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})

    expected = set()
    for message in messages:
        if message["role"] == "assistant":
            if expected:
                raise UserError("Anthropic assistant turn is missing its tool receipts")
            ids = [block["id"] for block in message["content"] if block["type"] == "tool_use"]
            expected = set(ids)
            if len(expected) != len(ids):
                raise UserError("Anthropic assistant turn has duplicate tool call IDs")
        else:
            receipts = [block for block in message["content"] if block["type"] == "tool_result"]
            ids = {block["tool_use_id"] for block in receipts}
            if len(receipts) != len(expected) or ids != expected:
                raise UserError("Anthropic tool receipts do not match the preceding assistant turn")
            if receipts:
                message["content"] = receipts + [block for block in message["content"]
                                                  if block["type"] != "tool_result"]
            expected.clear()
    if expected:
        raise UserError("Anthropic assistant turn is missing its tool receipts")
    if current_instructions is not None:
        system.extend({"type": "text", "text": text} for text in current_instructions if text)
    elif instructions:
        system.append({"type": "text", "text": instructions})
    return AnthropicMessages(messages=messages, system=system)


def decode_anthropic_thinking(block: "BetaThinkingBlock | BetaRedactedThinkingBlock") -> ThinkingPart:
    if block.type == "redacted_thinking":
        return ThinkingPart(content="", signature=block.data, provider_name="anthropic", id="redacted_thinking")
    return ThinkingPart(content=block.thinking, signature=block.signature, provider_name="anthropic")


def decode_anthropic_compaction(block: "BetaCompactionBlock") -> CompactionPart:
    details = block.model_dump(include={"encrypted_content", "signature"}, exclude_none=True)
    return CompactionPart(content=block.content, provider_name="anthropic", provider_details=details or None)


def decode_anthropic_response(message: "BetaMessage", *, route: str, endpoint: str,
                              model: str) -> ModelResponse:
    """Translate one completed native reply without changing block order or signature."""
    parts: list[ModelResponsePart] = []
    for block in message.content:
        if block.type == "text":
            parts.append(TextPart(content=block.text))
        elif block.type in ("thinking", "redacted_thinking"):
            parts.append(decode_anthropic_thinking(block))
        elif block.type == "tool_use":
            parts.append(ToolCallPart(tool_name=block.name, args=block.input, tool_call_id=block.id))
        elif block.type == "compaction":
            parts.append(decode_anthropic_compaction(block))
        else:
            raise UnexpectedModelBehavior(f"Unsupported native Anthropic reply block: {block.type}")

    details, finish = anthropic_response_details(message, route=route, model=model)
    return ModelResponse(
        parts=parts, model_name=message.model, provider_name="anthropic", provider_url=endpoint,
        provider_response_id=message.id, provider_details=details, finish_reason=finish,
        usage=anthropic_usage(message.usage.model_dump(exclude_unset=True)),
    )


def anthropic_response_details(
    message: "BetaMessage", *, route: str, model: str,
) -> tuple[dict[str, Any], FinishReason | None]:
    finish = cast("FinishReason | None", {
        "end_turn": "stop", "stop_sequence": "stop", "compaction": "stop",
        "max_tokens": "length", "model_context_window_exceeded": "length",
        "tool_use": "tool_call", "refusal": "content_filter",
    }.get(message.stop_reason))
    return {"linktools.anthropic_route": [route, model], "finish_reason": message.stop_reason}, finish


def anthropic_usage(counters: dict[str, Any]) -> RequestUsage:
    """Translate per-request cumulative counters; cache is part of normalized total input."""
    cache_keys = ("cache_read_input_tokens", "cache_creation_input_tokens")
    read, write = (counters.get(key) or 0 for key in cache_keys)
    # A final streaming update can change the write total without sending the TTL split again.
    one_hour = min((counters.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0), write)
    thinking = (counters.get("output_tokens_details") or {}).get("thinking_tokens") or 0
    details = {key: counters[key] for key in cache_keys if counters.get(key) is not None}
    if one_hour:
        details["ephemeral_1h_input_tokens"] = one_hour
    if thinking:
        details["thinking_tokens"] = thinking
    return RequestUsage(
        input_tokens=(counters.get("input_tokens") or 0) + read + write,
        output_tokens=counters.get("output_tokens") or 0, output_reasoning_tokens=thinking,
        cache_read_tokens=read, cache_write_tokens=write, cache_write_1h_tokens=one_hour,
        details=details,
    )
