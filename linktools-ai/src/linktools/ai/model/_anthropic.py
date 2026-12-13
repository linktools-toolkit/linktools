#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anthropic Messages model assembly."""

from types import TracebackType

try:
    from anthropic import DefaultAsyncHttpxClient
except ModuleNotFoundError as error:
    if error.name != "anthropic":
        raise
    raise ImportError('Anthropic model adapters require pip install "linktools-ai[anthropic]"') from error
from httpx2 import AsyncClient, Limits
from pydantic_ai.models import Model, ModelRequestParameters, ModelSettings
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import merge_model_settings

from ._anthropic_messages import ANTHROPIC_REQUEST_FIELDS, ANTHROPIC_REQUEST_SETTING_FIELDS
from ._binding import _ProviderModelBinding
from ._http import HttpClientOwner, capture_request, capture_response


class _OutputOnlyAnthropicModel(AnthropicModel):
    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        _ProviderModelBinding.validate_request_owners(
            merge_model_settings(self.settings, model_settings),
            wire_fields=ANTHROPIC_REQUEST_SETTING_FIELDS, request_fields=ANTHROPIC_REQUEST_FIELDS,
        )
        settings, parameters = super().prepare_request(model_settings, model_request_parameters)
        if parameters.output_mode == "native":
            _ProviderModelBinding.validate_request_owners(
                settings, wire_fields={}, request_fields=("output_config",),
            )
        return _ProviderModelBinding.prepare_output_tool_settings(
            settings, parameters, unsupported_settings=getattr(self, "unsupported_settings", ()),
        ), parameters


class _CapturedAnthropicProvider(AnthropicProvider):
    def __init__(self, *, base_url: str | None, api_key: str | None) -> None:
        self._http_owner = HttpClientOwner(self._new_client)
        super().__init__(base_url=base_url, api_key=api_key, http_client=self._http_owner.client)
        self.client.max_retries = 0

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
        route = settings.pop("anthropic_unsigned_thinking_route", None)
        if route is not None and (not isinstance(route, str) or not route.strip() or not self.base_url):
            raise ValueError("anthropic_unsigned_thinking_route requires a route ID and an explicit base_url")
        provider = _CapturedAnthropicProvider(base_url=self.base_url, api_key=self.api_key)
        if route is not None:
            from ._anthropic_direct import DirectAnthropicModel

            return DirectAnthropicModel(self.model, route=route, provider=provider, settings=settings,
                                        profile=self._sdk_profile())
        return _OutputOnlyAnthropicModel(self.model, provider=provider, settings=settings or None,
                                        profile=self._sdk_profile())
