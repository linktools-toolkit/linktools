#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experimental Anthropic Messages model assembled directly with the official SDK."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from anthropic import APIConnectionError, APIStatusError
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponseStreamEvent
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse, check_allow_model_requests
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.usage import RequestUsage

from ._anthropic_messages import (
    ANTHROPIC_REQUEST_FIELDS, ANTHROPIC_REQUEST_SETTING_FIELDS,
    anthropic_response_details, anthropic_usage, assemble_anthropic_messages,
    decode_anthropic_compaction, decode_anthropic_response, decode_anthropic_thinking,
)
from ._binding import _ProviderModelBinding


@contextmanager
def _api_errors(model: str, *, streaming: bool = False) -> Iterator[None]:
    try:
        yield
    except APIStatusError as error:
        raise ModelHTTPError(error.status_code, model, error.body,
                             headers=error.response.headers, in_stream=streaming) from error
    except APIConnectionError as error:
        raise ModelAPIError(model, "Anthropic transport failed", in_stream=streaming) from error


@dataclass
class _DirectAnthropicStream(StreamedResponse):
    events: Any
    configured_model: str
    route: str
    endpoint: str
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_model: str | None = None
    current_usage: RequestUsage = field(default_factory=RequestUsage)

    @property
    def model_name(self) -> str:
        return self.resolved_model or self.configured_model

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def provider_url(self) -> str:
        return self.endpoint

    @property
    def timestamp(self) -> datetime:
        return self.opened_at

    @property
    def usage(self) -> RequestUsage:
        return self.current_usage

    async def close_stream(self) -> None:
        await self.events.close()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        # StreamedResponse's documented subclass protocol owns event assembly,
        # tool-output promotion, and cancellation; this model only translates SSE.
        self.state = "incomplete"
        counters: dict[str, Any] = {}
        with _api_errors(self.configured_model, streaming=True):
            async for event in self.events:
                if event.type == "message_start":
                    self.provider_response_id = event.message.id
                    self.resolved_model = event.message.model
                    counters.update(event.message.usage.model_dump(exclude_unset=True, exclude_none=True))
                    self.current_usage = anthropic_usage(counters)
                elif event.type == "message_delta":
                    counters.update(event.usage.model_dump(exclude_unset=True, exclude_none=True))
                    self.current_usage = anthropic_usage(counters)
                elif event.type == "content_block_start":
                    block = event.content_block
                    if block.type in ("thinking", "redacted_thinking"):
                        yield self._parts_manager.handle_part(
                            vendor_part_id=event.index, part=decode_anthropic_thinking(block),
                        )
                    elif block.type == "text":
                        for item in self._parts_manager.handle_text_delta(vendor_part_id=event.index,
                                                                          content=block.text):
                            yield item
                    elif block.type == "tool_use":
                        for item in self._parts_manager.handle_tool_call_delta_events(
                            vendor_part_id=event.index, tool_name=block.name,
                            tool_call_id=block.id, args=block.input or None,
                        ):
                            yield item
                    elif block.type != "compaction":
                        raise UnexpectedModelBehavior(f"Unsupported native Anthropic stream block: {block.type}")
                elif event.type == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        items = self._parts_manager.handle_text_delta(vendor_part_id=event.index, content=delta.text)
                    elif delta.type == "thinking_delta":
                        items = self._parts_manager.handle_thinking_delta(
                            vendor_part_id=event.index, content=delta.thinking, provider_name="anthropic",
                        )
                    elif delta.type == "signature_delta":
                        items = self._parts_manager.handle_thinking_delta(
                            vendor_part_id=event.index, signature=delta.signature, provider_name="anthropic",
                        )
                    elif delta.type == "input_json_delta":
                        items = self._parts_manager.handle_tool_call_delta_events(
                            vendor_part_id=event.index, args=delta.partial_json,
                        )
                    elif delta.type == "compaction_delta":
                        continue  # The official SDK has assembled it by content_block_stop.
                    else:
                        raise UnexpectedModelBehavior(f"Unsupported native Anthropic stream delta: {delta.type}")
                    for item in items:
                        yield item
                elif event.type == "content_block_stop" and event.content_block.type == "compaction":
                    yield self._parts_manager.handle_part(
                        vendor_part_id=event.index, part=decode_anthropic_compaction(event.content_block),
                    )
                elif event.type == "message_stop":
                    self.provider_details, self.finish_reason = anthropic_response_details(
                        event.message, route=self.route, model=self.configured_model,
                    )
                    self.current_usage = anthropic_usage(event.message.usage.model_dump(exclude_unset=True))
                    self.state = "complete"
            if self.state != "complete":
                raise ModelAPIError(self.configured_model, "Anthropic stream ended before message_stop", in_stream=True)


class DirectAnthropicModel(Model):
    """Direct Messages adapter; no provider response is projected or rewritten by a second model."""

    def __init__(self, model: str, *, route: str, provider: AnthropicProvider,
                 settings: ModelSettings | None = None, profile: dict[str, object] | None = None) -> None:
        super().__init__(settings=settings, profile={
            **(profile or {}), "mimics_assistant_message_formatting": False,
            "supports_inline_system_prompts": False, "supports_request_scoped_system_prompts": False,
        })
        self._model = model
        self._route = route
        self._service = provider

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def system(self) -> str:
        return "anthropic"

    @property
    def provider(self) -> AnthropicProvider:
        return self._service

    @property
    def base_url(self) -> str:
        return self._service.base_url

    def _parameters(self, history: list[ModelMessage], settings: ModelSettings | None,
                    parameters: ModelRequestParameters) -> tuple[dict[str, Any], ModelRequestParameters]:
        if "extra_headers" in (settings or {}) and (settings or {})["extra_headers"] != (
            self.settings or {}
        ).get("extra_headers"):
            raise UserError("Cannot override routing headers on a direct Anthropic binding")
        _ProviderModelBinding.validate_request_owners(
            merge_model_settings(self.settings, settings),
            wire_fields=ANTHROPIC_REQUEST_SETTING_FIELDS, request_fields=ANTHROPIC_REQUEST_FIELDS,
        )
        settings, parameters = self.prepare_request(settings, parameters)
        settings = _ProviderModelBinding.prepare_output_tool_settings(settings, parameters) or {}
        if settings.get("anthropic_previous_message_id"):
            raise UserError("Direct Anthropic tool continuation requires stateless Messages")
        if settings.get("anthropic_context_management") is not None or settings.get("anthropic_container"):
            raise UserError("Direct Anthropic does not yet implement server-managed context or containers")
        if parameters.native_tools or parameters.output_mode not in {"text", "tool", "native"}:
            raise UserError("This direct Anthropic adapter does not support the requested model capabilities")
        native_thinking = settings.get("anthropic_thinking")
        if parameters.thinking is not None and not native_thinking:
            raise UserError("On a direct Anthropic binding, configure anthropic_thinking instead of unified thinking")
        current_instructions = parameters.instruction_parts
        message = assemble_anthropic_messages(
            history, route=self._route, endpoint=self.base_url, model=self.model_name,
            current_instructions=None if current_instructions is None else [part.content for part in current_instructions],
        )
        result: dict[str, Any] = {"model": self.model_name, "messages": message.messages,
                                  "max_tokens": settings.get("max_tokens") or 4096}
        if message.system:
            result["system"] = message.system
        tools = [*parameters.function_tools, *parameters.output_tools]
        if tools:
            result["tools"] = [
                {"name": tool.name, "description": tool.description or "",
                 "input_schema": tool.parameters_json_schema,
                 **({"strict": tool.strict} if tool.strict is not None else {})}
                for tool in tools
            ]
        for key in ("temperature", "top_p", "top_k", "stop_sequences", "extra_headers", "timeout", "extra_body"):
            if key in settings:
                result[key] = settings[key]
        if tools and settings.get("parallel_tool_calls") is False:
            result["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        if native_thinking:
            result["thinking"] = native_thinking
        if effort := settings.get("anthropic_effort"):
            result["output_config"] = {"effort": effort}
        if metadata := settings.get("anthropic_metadata"):
            result["metadata"] = metadata
        for key, wire in (("anthropic_cache_instructions", "system"),
                          ("anthropic_cache_tool_definitions", "tools")):
            marker = settings.get(key)
            if marker and result.get(wire):
                result[wire][-1]["cache_control"] = {"type": "ephemeral", "ttl": "5m" if marker is True else marker}
        if marker := settings.get("anthropic_cache"):
            result["cache_control"] = {"type": "ephemeral", "ttl": "5m" if marker is True else marker}
        if parameters.output_mode == "native":
            if parameters.output_object is None:
                raise UserError("Anthropic native output requires a schema")
            result.setdefault("output_config", {})["format"] = {
                "type": "json_schema", "schema": parameters.output_object.json_schema,
            }
        return result, parameters

    async def request(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                      model_request_parameters: ModelRequestParameters) -> ModelResponse:
        check_allow_model_requests()
        payload, _ = self._parameters(messages, model_settings, model_request_parameters)
        with _api_errors(self.model_name):
            message = await self.provider.client.beta.messages.create(**payload)
        return decode_anthropic_response(message, route=self._route, endpoint=self.base_url, model=self.model_name)

    async def count_tokens(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                           model_request_parameters: ModelRequestParameters) -> RequestUsage:
        check_allow_model_requests()
        payload, _ = self._parameters(messages, model_settings, model_request_parameters)
        request = {key: payload[key] for key in (
            "model", "messages", "system", "tools", "thinking", "tool_choice",
            "output_config", "cache_control", "extra_body", "extra_headers", "timeout",
        ) if key in payload}
        with _api_errors(self.model_name):
            usage = await self.provider.client.beta.messages.count_tokens(**request)
        return RequestUsage(input_tokens=usage.input_tokens)

    @asynccontextmanager
    async def request_stream(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters, run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        check_allow_model_requests()
        payload, parameters = self._parameters(messages, model_settings, model_request_parameters)
        with _api_errors(self.model_name):
            async with self.provider.client.beta.messages.stream(**payload) as stream:
                yield _DirectAnthropicStream(parameters, stream, self.model_name, self._route, self.base_url)
