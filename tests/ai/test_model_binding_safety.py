#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model binding must not expose credential material."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from pydantic_ai.exceptions import ModelHTTPError, RunCancelled, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.agent._model_resolver import _ModelResolver
from linktools.ai.model import ModelBinding, create_model_binding, model_binding_error
from linktools.ai.model._binding import _RetryingModel


def test_model_binding_contract_excludes_secret_material() -> None:
    registry = create_model_binding(api="openai", model="gpt-test", api_key="secret")
    binding = registry

    assert "secret" not in repr(binding)
    assert "secret" not in repr(dict(binding.contract))
    assert binding.model_identity == "openai:gpt-test"


@pytest.mark.parametrize("setting", ["timeout", "request_timeout", "first_event_timeout"])
def test_request_deadlines_do_not_change_durable_model_semantics(setting: str) -> None:
    first = create_model_binding(api="openai", model="gpt-test", model_settings={setting: 1.0, "temperature": 0.2})
    later = create_model_binding(api="openai", model="gpt-test", model_settings={setting: 9.0, "temperature": 0.2})
    semantic = create_model_binding(api="openai", model="gpt-test", model_settings={setting: 1.0, "temperature": 0.5})
    assert first.contract == later.contract
    assert first.contract != semantic.contract
    assert setting not in first.contract["settings"]


def test_static_connection_values_are_normalized() -> None:
    binding = create_model_binding(api="openai", model="gpt-test",
                           base_url="  https://EXAMPLE.com/v1/  ", api_key="   ")
    assert binding.base_url == "https://example.com/v1"
    assert binding.api_key is None


@pytest.mark.parametrize("field,value", [("timeout", 0), ("max_retries", -1), ("max_retries", None),
                                         ("retry_delay", -1), ("max_tokens", 0)])
def test_static_connection_and_request_settings_are_validated(field, value) -> None:
    with pytest.raises(ValueError):
        create_model_binding(api="openai", model="gpt-test",
                     **({"model_settings": {field: value}} if field in {"max_tokens", "timeout"} else {field: value}))


def test_model_route_capture_keeps_shared_binding_when_source_map_changes() -> None:
    original = create_model_binding(api="openai", model="gpt-old")
    source = {"target": original, "alias": original, "alias-2": original}
    snapshot = _ModelResolver(source)
    source["target"] = create_model_binding(api="openai", model="gpt-new")
    assert snapshot.resolve("target") is original
    assert snapshot.resolve("alias") is original
    assert snapshot.resolve("alias-2") is original
    assert _ModelResolver(source).resolve("target").model_identity == "openai:gpt-new"
    with pytest.raises(AttributeError):
        snapshot.resolve("alias").model = "changed"


def test_model_resolver_requires_an_existing_route() -> None:
    with pytest.raises(AIError) as raised:
        _ModelResolver({}).resolve("missing")
    assert raised.value.code is ErrorCode.MODEL_CONNECTION_NOT_FOUND


@pytest.mark.parametrize(
    "error",
    (
        TimeoutError("execution deadline"),
        RunCancelled("cancelled"),
        UnexpectedModelBehavior("output"),
    ),
)
def test_model_binding_projection_leaves_execution_and_output_failures_to_callers(
    error: Exception,
) -> None:
    assert model_binding_error(error) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("after_stream_entry", (False, True))
async def test_model_transport_retry_stops_after_stream_entry(
    after_stream_entry: bool,
) -> None:
    error = ModelHTTPError(503, "model", body={"secret": "provider response"})

    class Provider(TestModel):
        attempts = 0

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[object] | None = None,
        ) -> AsyncIterator[StreamedResponse]:
            self.attempts += 1
            if self.attempts == 1 and not after_stream_entry:
                raise error
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context,
            ) as response:
                yield response
                if after_stream_entry:
                    raise error

    provider = Provider()
    model = _RetryingModel(provider, 2, 0)

    async def request() -> None:
        async with model.request_stream([], None, ModelRequestParameters()):
            pass

    if after_stream_entry:
        with pytest.raises(ModelHTTPError) as captured:
            await request()
        assert captured.value is error
        assert provider.attempts == 1
    else:
        await request()
        assert provider.attempts == 2


@pytest.mark.parametrize("api", ["openai", "openai-responses", "anthropic"])
def test_model_transport_builtins_preserve_explicit_policy_and_binding_contract(api):
    from linktools.ai.core.defaults import DEFAULTS

    binding = create_model_binding(api=api, model="test-model")
    settings = DEFAULTS["model_transport"]
    assert (
        binding.max_retries, binding.retry_delay,
        binding.retry_max_delay, binding.retry_backoff_factor,
    ) == (settings["max_retries"], settings["retry_delay"],
          settings["retry_max_delay"], settings["retry_backoff_factor"])
    explicit = create_model_binding(
        api=api, model="test-model", max_retries=0, retry_delay=0,
        retry_max_delay=3, retry_backoff_factor=1,
    )
    assert explicit.max_retries == 0 and explicit.retry_delay == 0
    assert explicit.retry_max_delay == 3 and explicit.retry_backoff_factor == 1
    assert explicit.contract == binding.contract
