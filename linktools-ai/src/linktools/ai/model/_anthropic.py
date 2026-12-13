#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anthropic Messages model assembly."""

from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import TracebackType
from typing import TYPE_CHECKING, Any

from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    CompactionPart, ModelMessage, ModelRequest, ModelResponse,
    RetryPromptPart, ThinkingPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.usage import RequestUsage

try:
    from anthropic import DefaultAsyncHttpxClient
except ModuleNotFoundError as error:
    if error.name != "anthropic":
        raise
    raise ImportError('Anthropic model adapters require pip install "linktools-ai[anthropic]"') from error
from httpx2 import AsyncClient, Limits, URL
from pydantic_ai.models import Model, ModelRequestParameters, ModelSettings, StreamedResponse
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.settings import merge_model_settings

from ._binding import _ProviderModelBinding
from ._http import HttpClientOwner, capture_request, capture_response

if TYPE_CHECKING:
    from anthropic import APIRequest, AsyncAPIResponse, AsyncCallNext
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.models.batch import BatchRequest, EncodedBatchRequest


# These are ownership names, not a serializer or an extension allowlist. Unified
# thinking/cache remain SDK fallbacks; only explicit native controls own these objects.
_REQUEST_SETTING_FIELDS = {
    "max_tokens": "max_tokens", "temperature": "temperature", "top_p": "top_p",
    "top_k": "top_k", "stop_sequences": "stop_sequences",
    "service_tier": "service_tier", "anthropic_service_tier": "service_tier",
    "anthropic_metadata": "metadata", "anthropic_thinking": "thinking",
    "anthropic_effort": "output_config", "anthropic_task_budget": "output_config",
    "anthropic_speed": "speed",
    "anthropic_cache": "cache_control", "anthropic_cache_diagnostics": "diagnostics",
}
_REQUEST_FIELDS = (
    "model", "messages", "system", "tools", "tool_choice", "mcp_servers", "stream",
    "container", "context_management",
)


_UNSIGNED_THINKING_ROUTE = "anthropic_unsigned_thinking_route"
_REPLAY_ORIGIN = "linktools.anthropic_unsigned_thinking_origin"
_REPLAY_PREFIX = "linktools.anthropic_unsigned_thinking_prefix"


@dataclass(frozen=True)
class _UnsignedToolReplay:
    model: str
    endpoint: URL
    prefixes: dict[tuple[str, ...], list[dict[str, Any]]]

    def _apply(self, body: object) -> dict[str, Any]:
        if not isinstance(body, dict) or body.get("model") != self.model:
            raise UnexpectedModelBehavior("Anthropic unsigned thinking continuation changed model")
        messages = list(body["messages"])
        remaining = self.prefixes.copy()
        for index, (assistant, receipt) in enumerate(zip(messages, messages[1:])):
            if assistant["role"] != "assistant" or receipt["role"] != "user":
                continue
            blocks, returned = assistant["content"], receipt["content"]
            if not isinstance(blocks, list) or not isinstance(returned, list):
                continue
            ids = tuple(block["id"] for block in blocks if block.get("type") == "tool_use")
            if ids not in remaining:
                continue
            if set(ids) != {block["tool_use_id"] for block in returned if block.get("type") == "tool_result"}:
                raise UnexpectedModelBehavior("Anthropic unsigned thinking continuation lost its tool pairing")
            messages[index] = {**assistant, "content": remaining.pop(ids) + blocks}
        if remaining:
            raise UnexpectedModelBehavior("Anthropic unsigned thinking continuation was not serialized")
        return {**body, "messages": messages}


_UNSIGNED_TOOL_REPLAY: ContextVar[_UnsignedToolReplay | None] = ContextVar(
    "anthropic_unsigned_tool_replay", default=None,
)


async def _restore_thinking(request: "APIRequest", call_next: "AsyncCallNext") -> "AsyncAPIResponse[Any]":
    replay = _UNSIGNED_TOOL_REPLAY.get()
    if replay is not None and request.method.upper() == "POST":
        url = URL(request.url)
        if ((url.is_absolute_url and (url.scheme, url.host, url.port) != (
                replay.endpoint.scheme, replay.endpoint.host, replay.endpoint.port))
                or not url.path.endswith(("/messages", "/messages/count_tokens"))):
            raise UnexpectedModelBehavior("Anthropic unsigned thinking continuation requires the admitted Messages endpoint")
        request = request.copy(body=replay._apply(request.json))
    return await call_next(request)


class _OutputOnlyAnthropicModel(AnthropicModel):
    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        _ProviderModelBinding.validate_request_owners(
            merge_model_settings(self.settings, model_settings),
            wire_fields=_REQUEST_SETTING_FIELDS, request_fields=_REQUEST_FIELDS,
        )
        settings, parameters = super().prepare_request(model_settings, model_request_parameters)
        if parameters.output_mode == "native":
            _ProviderModelBinding.validate_request_owners(
                settings, wire_fields={}, request_fields=("output_config",),
            )
        return _ProviderModelBinding.prepare_output_tool_settings(
            settings, parameters, unsupported_settings=getattr(self, "unsupported_settings", ()),
        ), parameters


class _NativeContinuationAnthropicModel(_OutputOnlyAnthropicModel):
    def __init__(self, model: str, *, provider: AnthropicProvider, settings: ModelSettings,
                 profile: ModelProfileSpec | None, route: str) -> None:
        super().__init__(model, provider=provider, settings=settings, profile=profile)
        self._replay_origin = [route, self.model_name]
        self._replay_url = provider.base_url

    def _require_route(self, settings: ModelSettings | None) -> None:
        if (merge_model_settings(self.settings, settings) or {}).get("anthropic_previous_message_id"):
            raise UserError("Unsigned Anthropic replay requires stateless Messages, not message threads")
        # Dynamic headers can select a different backend after history preparation.
        if "extra_headers" in (settings or {}) and (settings or {})["extra_headers"] != (
            self.settings or {}
        ).get("extra_headers"):
            raise UnexpectedModelBehavior("Cannot override routing headers with unsigned Anthropic replay enabled")

    @classmethod
    def _replay_window_start(cls, messages: list[ModelMessage]) -> int:
        # Only the suffix after a model-produced summary can require native
        # replay. Let the SDK decide whether to trim the untouched prefix.
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, ModelResponse) and any(isinstance(part, CompactionPart)
                                                          for part in message.parts):
                return index + 1
        return 0

    def _project_history(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        projected = None
        start = self._replay_window_start(messages)
        for index in range(start, len(messages) - 1):
            reply, receipt = messages[index], messages[index + 1]
            if (not isinstance(reply, ModelResponse) or not isinstance(receipt, ModelRequest)
                    or reply.finish_reason != "tool_call" or reply.provider_name != "anthropic"
                    or reply.provider_url != self._replay_url
                    or (reply.provider_details or {}).get(_REPLAY_ORIGIN) != self._replay_origin):
                continue
            thinking = [part for part in reply.parts if isinstance(part, ThinkingPart)]
            calls = [part for part in reply.parts if isinstance(part, ToolCallPart)]
            if (not thinking or not calls or reply.parts[:len(thinking)] != thinking
                    or any(part.signature != "" or not part.content or part.provider_name != "anthropic"
                           for part in thinking)
                    or {part.tool_call_id for part in calls} != {part.tool_call_id for part in receipt.parts
                        if isinstance(part, (ToolReturnPart, RetryPromptPart))}):
                continue
            details = {
                **(reply.provider_details or {}),
                _REPLAY_PREFIX: [
                    {"type": "thinking", "thinking": part.content, "signature": part.signature}
                    for part in thinking
                ],
            }
            if projected is None:
                projected = messages.copy()
            projected[index] = replace(reply, parts=reply.parts[len(thinking):], provider_details=details)
        return messages if projected is None else projected

    def prepare_messages(
        self, messages: list[ModelMessage], model_request_parameters: ModelRequestParameters | None = None,
    ) -> list[ModelMessage]:
        # Project before the SDK classifies unsigned reasoning as user-channel text.
        return super().prepare_messages(self._project_history(messages), model_request_parameters)

    @contextmanager
    def _continuation(self, messages: list[ModelMessage], settings: ModelSettings | None) -> Iterator[list[ModelMessage]]:
        self._require_route(settings)
        outbound = self._project_history(messages)
        prefixes = {}
        for index in range(self._replay_window_start(outbound), len(outbound)):
            message = outbound[index]
            if isinstance(message, ModelResponse) and (prefix := (message.provider_details or {}).get(_REPLAY_PREFIX)):
                ids = tuple(part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart))
                if ids in prefixes:
                    raise UnexpectedModelBehavior("Ambiguous Anthropic unsigned thinking tool continuation")
                prefixes[ids] = prefix
        replay = _UnsignedToolReplay(self.model_name, URL(self._replay_url), prefixes) if prefixes else None
        token = _UNSIGNED_TOOL_REPLAY.set(replay)
        try:
            yield outbound
        finally:
            _UNSIGNED_TOOL_REPLAY.reset(token)

    def _restore_history(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        # Batch and compaction are not immediate Messages tool continuations.
        restored = None
        for index, message in enumerate(messages):
            if not isinstance(message, ModelResponse) or not (prefix := (
                message.provider_details or {}
            ).get(_REPLAY_PREFIX)):
                continue
            details = dict(message.provider_details or {})
            details.pop(_REPLAY_PREFIX)
            parts = [ThinkingPart(content=block["thinking"], signature=block["signature"],
                                  provider_name="anthropic") for block in prefix]
            if restored is None:
                restored = messages.copy()
            restored[index] = replace(message, parts=[*parts, *message.parts], provider_details=details)
        return messages if restored is None else restored

    async def batch_encode(self, request: "BatchRequest") -> "EncodedBatchRequest":
        self._require_route(request.model_settings)
        return await super().batch_encode(replace(request, messages=self._restore_history(request.messages)))

    async def compact_messages(
        self, request_context: "ModelRequestContext", *, instructions: str | None = None,
    ) -> ModelResponse:
        self._require_route(request_context.model_settings)
        return await super().compact_messages(
            replace(request_context, messages=self._restore_history(request_context.messages)),
            instructions=instructions,
        )

    async def request(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                      model_request_parameters: ModelRequestParameters) -> ModelResponse:
        with self._continuation(messages, model_settings) as outbound:
            response = await super().request(outbound, model_settings, model_request_parameters)
        response.provider_details = {**(response.provider_details or {}), _REPLAY_ORIGIN: self._replay_origin}
        return response

    @asynccontextmanager
    async def request_stream(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters, run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        async with AsyncExitStack() as stack:
            with self._continuation(messages, model_settings) as outbound:
                response = await stack.enter_async_context(
                    super().request_stream(outbound, model_settings, model_request_parameters, run_context),
                )
            response.provider_details = {**(response.provider_details or {}), _REPLAY_ORIGIN: self._replay_origin}
            yield response

    async def count_tokens(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                           model_request_parameters: ModelRequestParameters) -> RequestUsage:
        with self._continuation(messages, model_settings) as outbound:
            return await super().count_tokens(outbound, model_settings, model_request_parameters)


class _CapturedAnthropicProvider(AnthropicProvider):
    def __init__(self, *, base_url: str | None, api_key: str | None, native_continuation: bool = False) -> None:
        self._http_owner = HttpClientOwner(self._new_client)
        super().__init__(base_url=base_url, api_key=api_key, http_client=self._http_owner.client)
        self.client.max_retries = 0
        if native_continuation:
            with_middleware = getattr(self.client, "with_middleware", None)
            if not callable(with_middleware):
                raise UserError("Unsigned Anthropic replay requires an Anthropic SDK with middleware support")
            super().__init__(anthropic_client=with_middleware(_restore_thinking))

    @staticmethod
    def _new_client() -> DefaultAsyncHttpxClient:
        return DefaultAsyncHttpxClient(
            limits=Limits(), follow_redirects=False,
            event_hooks={"request": [capture_request], "response": [capture_response]},
        )

    def _replace_client(self, client: AsyncClient) -> None:
        super().__init__(anthropic_client=self.client.with_options(http_client=client))

    async def __aenter__(self) -> "_CapturedAnthropicProvider":
        await self._http_owner.acquire(self._replace_client)
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None,
                        exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        await self._http_owner.release()


class _AnthropicModelBinding(_ProviderModelBinding):
    __slots__ = ()
    api = "anthropic"
    _provider = "anthropic"

    def _build_model(self, settings: ModelSettings) -> Model:
        route = settings.pop(_UNSIGNED_THINKING_ROUTE, None)
        if route is not None and (not isinstance(route, str) or not route.strip() or not self.base_url):
            raise ValueError("anthropic_unsigned_thinking_route requires a route ID and an explicit base_url")
        provider = _CapturedAnthropicProvider(base_url=self.base_url, api_key=self.api_key,
                                              native_continuation=route is not None)
        if route is not None:
            return _NativeContinuationAnthropicModel(self.model, provider=provider, settings=settings,
                                                     profile=self._sdk_profile(), route=route)
        return _OutputOnlyAnthropicModel(self.model, provider=provider, settings=settings or None,
                                        profile=self._sdk_profile())
