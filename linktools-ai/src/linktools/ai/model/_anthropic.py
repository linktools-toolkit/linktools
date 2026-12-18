#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anthropic Messages model assembly."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from types import TracebackType
from typing import Any

try:
    from anthropic import DefaultAsyncHttpxClient
except ModuleNotFoundError as error:
    if error.name != "anthropic":
        raise
    raise ImportError('Anthropic model adapters require pip install "linktools-ai[anthropic]"') from error
from httpx2 import AsyncClient, Limits
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, ModelSettings, StreamedResponse
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import merge_model_settings
from pydantic_ai.usage import RequestUsage

from ._anthropic_thinking import ANTHROPIC_REQUESTED_MODEL_METADATA_KEY, UnsignedThinkingAuth
from ._binding import _ProviderModelBinding
from ._http import HttpClientOwner, capture_request, capture_response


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


class _GatewayAnthropicModel(_OutputOnlyAnthropicModel):
    def __init__(self, model_name: str, *, replay: UnsignedThinkingAuth, **kwargs: Any) -> None:
        self._replay = replay
        super().__init__(model_name, **kwargs)

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        settings = merge_model_settings(self.settings, model_settings) or {}
        if settings.get("anthropic_previous_message_id") == "auto":
            raise ValueError("Unsigned thinking replay requires full Anthropic message history")
        return super().prepare_request(model_settings, model_request_parameters)

    async def request(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        with self._replay.project(messages, provider_url=str(self.base_url), model_name=self.model_name) as projected:
            response = await super().request(projected, model_settings, model_request_parameters)
        response.metadata = {**(response.metadata or {}), ANTHROPIC_REQUESTED_MODEL_METADATA_KEY: self.model_name}
        return response

    async def count_tokens(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        with self._replay.project(messages, provider_url=str(self.base_url), model_name=self.model_name) as projected:
            return await super().count_tokens(projected, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters, run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        with self._replay.project(messages, provider_url=str(self.base_url), model_name=self.model_name) as projected:
            async with super().request_stream(projected, model_settings, model_request_parameters, run_context) as streamed:
                streamed.metadata = {**(streamed.metadata or {}), ANTHROPIC_REQUESTED_MODEL_METADATA_KEY: self.model_name}
                yield streamed


class _CapturedAnthropicProvider(AnthropicProvider):
    def __init__(self, *, base_url: str | None, api_key: str | None, replay: UnsignedThinkingAuth | None = None) -> None:
        self._replay = replay
        self._http_owner = HttpClientOwner(self._new_client)
        super().__init__(base_url=base_url, api_key=api_key, http_client=self._http_owner.client)
        self.client.max_retries = 0

    def _new_client(self) -> DefaultAsyncHttpxClient:
        return DefaultAsyncHttpxClient(
            limits=Limits(), follow_redirects=False,
            auth=self._replay,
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
        profile = dict(self.profile)
        allow_unsigned_thinking = profile.pop("anthropic_replay_unsigned_thinking", False)
        if not isinstance(allow_unsigned_thinking, bool):
            raise TypeError("profile.anthropic_replay_unsigned_thinking must be a boolean")
        replay = UnsignedThinkingAuth() if allow_unsigned_thinking else None
        provider = _CapturedAnthropicProvider(base_url=self.base_url, api_key=self.api_key, replay=replay)
        if replay is not None:
            return _GatewayAnthropicModel(self.model, replay=replay, provider=provider,
                                         settings=settings or None, profile=profile or None)
        return _OutputOnlyAnthropicModel(self.model, provider=provider, settings=settings or None, profile=profile or None)
