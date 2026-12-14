#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protocol-specific model construction without route or client ownership."""

from collections.abc import Mapping, Sequence

from ..core import JsonValue
from ..core.defaults import DEFAULTS
from ..errors import AIError, ErrorCode
from ._contract import ModelBinding


def create_model_binding(
    *,
    api: str,
    model: str,
    input_types: Sequence[str] = (),
    settings: Mapping[str, JsonValue] | None = None,
    profile: Mapping[str, JsonValue] | None = None,
    base_url: "str | None" = None,
    api_key: "str | None" = None,
    max_retries: int = DEFAULTS["model_transport"]["max_retries"],
    retry_delay: "int | float" = DEFAULTS["model_transport"]["retry_delay"],
    retry_max_delay: "int | float" = DEFAULTS["model_transport"]["retry_max_delay"],
    retry_backoff_factor: "int | float" = DEFAULTS["model_transport"]["retry_backoff_factor"],
) -> ModelBinding:
    """Construct a binding without creating a client or resolving credentials.

    ``api`` selects openai, openai-responses or anthropic.
    ``settings`` accepts JSON-valued SDK settings, including provider-specific
    settings and ``extra_body`` for native fields. ``profile`` accepts JSON-valued
    SDK profile overrides, including ``context_window``. For a verified
    Anthropic-compatible gateway, opt in with
    ``profile={"anthropic_replay_unsigned_thinking": True}``. Enable it only on
    routes verified to accept unsigned thinking. It is replayed to its source model
    on that gateway; use full message history, not Anthropic message threads. Request limits and
    timeouts belong only to ``settings``. Transport retries belong to this factory;
    ``settings.max_retries`` may only be omitted or zero. Authentication
    stays in connection parameters;
    request-body values are durable configuration and must not contain secrets.
    """
    if api == "openai":
        from ._openai import _OpenAIModelBinding as binding_type
    elif api == "openai-responses":
        from ._openai import _OpenAIResponsesModelBinding as binding_type
    elif api == "anthropic":
        from ._anthropic import _AnthropicModelBinding as binding_type
    else:
        raise AIError(
            ErrorCode.MODEL_CONFIG_INVALID,
            "Unsupported model API; expected openai, openai-responses or anthropic",
            retryable=False,
            safe_details={"reason": "unsupported_model_api"},
        )
    return binding_type(
        model=model,
        input_types=input_types,
        model_settings={} if settings is None else settings,
        profile={} if profile is None else profile,
        base_url=base_url,
        api_key=api_key,
        max_retries=max_retries,
        retry_delay=retry_delay,
        retry_max_delay=retry_max_delay,
        retry_backoff_factor=retry_backoff_factor,
    )


__all__ = ["create_model_binding"]
