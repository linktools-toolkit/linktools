"""Replay compatible gateways' unsigned thinking without changing SDK history."""
import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from uuid import uuid4

from httpx2 import Auth, Request, Response
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ThinkingPart


# The wire response names the resolved model; only the request owner knows the binding name.
ANTHROPIC_REQUESTED_MODEL_METADATA_KEY = "linktools.anthropic.requested_model"


class UnsignedThinkingAuth(Auth):
    def __init__(self) -> None:
        self._wire_blocks = ContextVar[dict[str, dict[str, str]] | None](
            "anthropic_unsigned_thinking_blocks", default=None,
        )

    @contextmanager
    def project(
        self, messages: list[ModelMessage], *, provider_url: str, model_name: str,
    ) -> Iterator[list[ModelMessage]]:
        blocks = {}
        projected = []
        prefix = None
        for message in messages:
            if (
                not isinstance(message, ModelResponse)
                or message.provider_name != "anthropic"
                or message.provider_url != provider_url
                or (message.metadata or {}).get(ANTHROPIC_REQUESTED_MODEL_METADATA_KEY) != model_name
                or message.state != "complete"
                or message.finish_reason not in ("tool_call", "stop")
            ):
                projected.append(message)
                continue
            parts = []
            for part in message.parts:
                if (
                    not isinstance(part, ThinkingPart) or part.signature
                    or part.provider_name != "anthropic" or part.id or not part.content
                ):
                    parts.append(part)
                    continue
                if prefix is None:
                    prefix = uuid4().hex
                marker = f"linktools-unsigned-thinking:{prefix}:{len(blocks)}"
                # A private, per-request structural position. No marker reaches the gateway.
                block = {"type": "thinking", "thinking": part.content}
                if part.signature is not None:
                    block["signature"] = part.signature
                blocks[marker] = block
                parts.append(TextPart(marker))
            projected.append(replace(message, parts=parts))
        token = self._wire_blocks.set(blocks or None)
        try:
            yield projected if blocks else messages
        finally:
            self._wire_blocks.reset(token)

    def auth_flow(self, request: Request) -> Generator[Request, Response, None]:
        blocks = self._wire_blocks.get()
        if not blocks or request.method != "POST" or not request.url.path.endswith(("/messages", "/messages/count_tokens")):
            yield request
            return
        body = json.loads(request.content)
        changed = False
        for message in body["messages"]:
            if not isinstance(message["content"], list):
                continue
            content = message["content"]
            for i, part in enumerate(content):
                if part["type"] != "text" or (marker := part["text"]) not in blocks:
                    continue
                if message["role"] != "assistant":
                    raise RuntimeError("Unsigned thinking must stay in the assistant message")
                content[i] = blocks[marker]
                if cache_control := part.get("cache_control"):
                    # Thinking cannot carry a breakpoint; keep it on the preceding
                    # cacheable block of this assistant turn, as with native thinking.
                    for previous in reversed(content[:i]):
                        if "cache_control" in previous:
                            break
                        if previous["type"] in ("text", "tool_use", "server_tool_use", "mcp_tool_result"):
                            previous["cache_control"] = cache_control
                            break
                changed = True
        # The SDK can drop older history entirely when it applies provider compaction.
        if not changed:
            yield request
            return
        headers = request.headers.copy()
        headers.pop("content-length", None)
        yield Request(request.method, request.url, headers=headers, json=body, extensions=request.extensions)
