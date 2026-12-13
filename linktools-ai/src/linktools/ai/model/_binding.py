#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Immutable model semantics, static connection settings and bounded transport retries."""

import asyncio
import math
import random
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import InitVar, dataclass, field
from typing import ClassVar, cast

from urllib.parse import urlsplit, urlunsplit

from linktools.core import environ
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior, UserError
from pydantic_ai import exceptions as sdk_errors
from pydantic_ai.models import Model, ModelMessage, ModelRequestContext, ModelRequestParameters, ModelResponse, ModelSettings, StreamedResponse, RunContext as PydanticRunContext
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.usage import RequestUsage

from ..core import ImmutableJsonMapping, JsonValue
from ..core.defaults import DEFAULTS
from ..errors import AIError, ErrorCode
from ._contract import ModelBinding
from ._errors import _is_context_window_error, _is_quota_error
from ._input import expand_input_types, validate_model_inputs, validate_provider_inputs
from ._stream import _RetryingStreamedResponse
from ._client_request import ModelClientRequestRecorder

_logger = environ.get_logger("ai.model.binding")

# SDK operational controls are not durable model request semantics.
_TRANSPORT_SETTINGS = frozenset({"timeout", "request_timeout", "first_event_timeout", "max_retries", "extra_headers"})

@dataclass(frozen=True, slots=True)
class _ProviderModelBinding:
    api: ClassVar[str] = "openai"
    _provider: ClassVar[str] = "openai"
    model: str
    base_url: "str | None" = None
    api_key: "str | None" = field(default=None, repr=False, compare=False)
    max_retries: int = DEFAULTS["model_transport"]["max_retries"]
    retry_delay: "int | float" = DEFAULTS["model_transport"]["retry_delay"]
    retry_max_delay: "int | float" = DEFAULTS["model_transport"]["retry_max_delay"]
    retry_backoff_factor: "int | float" = DEFAULTS["model_transport"]["retry_backoff_factor"]

    context_window: int | None = None
    model_settings: Mapping[str, JsonValue] = field(default_factory=dict, repr=False)
    profile: Mapping[str, JsonValue] = field(default_factory=dict, repr=False)
    input_types: InitVar[Sequence[str]] = ()
    _input_mime_types: tuple[str, ...] = field(init=False)

    def __post_init__(self, input_types: Sequence[str]) -> None:
        _validate_positive_integer("context_window", self.context_window)
        if not isinstance(self.model_settings, Mapping):
            raise TypeError("model_settings must be a JSON mapping")
        if not isinstance(self.profile, Mapping):
            raise TypeError("profile must be a JSON mapping")
        if "context_window" in self.profile:
            raise ValueError("Use context_window= instead of profile.context_window")
        object.__setattr__(self, "profile", ImmutableJsonMapping(self.profile))
        settings = ImmutableJsonMapping(self.model_settings)
        object.__setattr__(self, "model_settings", settings)
        _validate_sdk_retry_settings(settings)
        _validate_positive_number("model_settings.request_timeout", settings.get("request_timeout"))
        model = self.model.strip().removeprefix(f"{self.provider}:")
        if not model:
            raise ValueError("model binding is incomplete")
        object.__setattr__(self, "_input_mime_types", expand_input_types(input_types))
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "base_url", _normalize_base_url(self.base_url))
        if self.api_key is not None and not self.api_key.strip():
            object.__setattr__(self, "api_key", None)
        _validate_positive_number("model_settings.timeout", settings.get("timeout"))
        _validate_non_negative_integer("max_retries", self.max_retries)
        _validate_non_negative_number("retry_delay", self.retry_delay)
        _validate_finite_number_at_least("retry_max_delay", self.retry_max_delay, 0)
        _validate_finite_number_at_least("retry_backoff_factor", self.retry_backoff_factor, 1)
        _validate_positive_integer("model_settings.max_tokens", settings.get("max_tokens"))

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_identity(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def contract(self) -> "dict[str, JsonValue]":
        settings = {key: value for key, value in self.model_settings.items()
                    if key not in _TRANSPORT_SETTINGS}
        result: dict[str, JsonValue] = {
            "provider": self.provider,
            "model_identity": self.model_identity,
            "settings": settings,
        }
        result["input_mime_types"] = list(self._input_mime_types)
        if self.api != "openai":
            result["api"] = self.api
        if self.context_window is not None:
            result["context_window"] = self.context_window
        if self.profile:
            result["profile"] = dict(self.profile)
        return result

    def materialize(self) -> Model:
        try:
            settings = cast(ModelSettings, dict(self.model_settings))

            model = self._build_model(settings)
        except UserError as error:
            raise AIError(
                ErrorCode.MODEL_CONFIG_INVALID,
                retryable=False,
                safe_details={
                    "provider": self.provider,
                    "reason": "provider_configuration_invalid",
                },
            ) from error
        _logger.debug(
            "Model materialized: model=%s credential=%s",
            self.model,
            self.api_key is not None,
        )
        return _RetryingModel(
            model,
            self.max_retries,
            self.retry_delay,
            retry_max_delay=self.retry_max_delay,
            retry_backoff_factor=self.retry_backoff_factor,
            input_binding=self,
        )


    def _sdk_profile(self) -> dict[str, object] | None:
        profile: dict[str, object] = dict(self.profile)
        if self.context_window is not None:
            profile["context_window"] = self.context_window
        return profile or None

    def _build_model(self, settings: ModelSettings) -> Model:
        raise NotImplementedError

    @classmethod
    def validate_request_owners(
        cls,
        settings: ModelSettings | None,
        *,
        wire_fields: Mapping[str, str | tuple[str, ...]],
        request_fields: Collection[str],
    ) -> None:
        """Reject competing owners without interpreting or rewriting extension values."""
        _validate_sdk_retry_settings(settings)
        if not settings or not isinstance(extra_body := settings.get("extra_body"), Mapping):
            return
        for wire_field in request_fields:
            if wire_field in extra_body:
                raise AIError(
                    ErrorCode.MODEL_CONFIG_INVALID,
                    f"extra_body.{wire_field} is owned by the model request",
                    retryable=False, safe_details={"field": wire_field, "owner": "model_request"},
                )
        for setting, fields in wire_fields.items():
            if setting not in settings:
                continue
            for wire_field in (fields,) if isinstance(fields, str) else fields:
                if wire_field in extra_body:
                    raise AIError(
                        ErrorCode.MODEL_CONFIG_INVALID,
                        f"{setting} and extra_body.{wire_field} configure the same request object; "
                        "use the model setting or the complete extra_body object, not both",
                        retryable=False, safe_details={"field": wire_field, "owner": setting},
                    )

    @classmethod
    def prepare_output_tool_settings(
        cls,
        settings: ModelSettings | None,
        parameters: ModelRequestParameters,
        *,
        unsupported_settings: Collection[str] = (),
    ) -> ModelSettings | None:
        """Default a resolved output-only request to one terminal tool call."""
        if (
            parameters.output_mode != "tool"
            or parameters.allow_text_output
            or parameters.function_tools
            or parameters.native_tools
            or len(parameters.output_tools) != 1
            or "parallel_tool_calls" in (settings or {})
            or "parallel_tool_calls" in unsupported_settings
        ):
            return settings
        return {**(settings or {}), "parallel_tool_calls": False}

def _validate_sdk_retry_settings(settings: Mapping[str, object] | None) -> None:
    if settings is not None and "max_retries" in settings:
        value = settings["max_retries"]
        if type(value) is not int or value != 0:
            raise AIError(
                ErrorCode.MODEL_CONFIG_INVALID,
                "model_settings.max_retries must be 0 or omitted; "
                "configure transport retries with create_model_binding(max_retries=...)",
                retryable=False, safe_details={"field": "max_retries", "owner": "model_binding"},
            )


def _validate_positive_number(name: str, value: "int | float | None") -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")


def _validate_positive_integer(name: str, value: "int | None") -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_non_negative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_non_negative_number(name: str, value: "int | float") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")


def _validate_finite_number_at_least(name: str, value: "int | float", minimum: int) -> None:
    try:
        valid = (
            not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= minimum
        )
    except OverflowError:
        valid = False
    if not valid:
        requirement = "non-negative number" if minimum == 0 else f"number at least {minimum}"
        raise ValueError(f"{name} must be a finite {requirement}")


class _RetryingModel(WrapperModel):
    """Finite transport retries with increasing waits at the public Model boundary.

    ``retry_delay`` is the initial base, multiplied by ``retry_backoff_factor``
    after each wait. Local waits are capped at ``retry_max_delay``, or that base
    if larger, with up to 25% additive jitter. A provider's Retry-After remains
    a lower bound, not a local cap.
    Caller cancellation and the SDK's request_timeout own the overall deadline.
    """

    def __init__(
        self,
        wrapped: Model,
        max_retries: int,
        retry_delay: "int | float",
        *,
        retry_max_delay: "int | float" = DEFAULTS["model_transport"]["retry_max_delay"],
        retry_backoff_factor: "int | float" = DEFAULTS["model_transport"]["retry_backoff_factor"],
        input_binding: ModelBinding | None = None,
    ) -> None:
        super().__init__(wrapped)
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._retry_max_delay = retry_max_delay
        self._retry_backoff_factor = retry_backoff_factor
        self._input_binding = input_binding

    def validate_inputs(self, value: object) -> None:
        """Validate against the immutable contract that built this provider."""
        if self._input_binding is None:
            raise AIError(ErrorCode.MODEL_CONFIG_INVALID, retryable=False,
                          safe_details={"reason": "model_input_contract_unknown"})
        validate_model_inputs(self._input_binding, value)

    async def count_tokens(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        if self._input_binding is not None:
            validate_provider_inputs(self._input_binding, messages)
        return await self.wrapped.count_tokens(messages, model_settings, model_request_parameters)

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None,
    ) -> ModelResponse:
        if self._input_binding is not None:
            validate_provider_inputs(self._input_binding, request_context.messages)
        return await self.wrapped.compact_messages(request_context, instructions=instructions)

    def _request_retries(self, settings: ModelSettings | None) -> int:
        _validate_sdk_retry_settings(self.settings)
        _validate_sdk_retry_settings(settings)
        return self._max_retries

    async def _wait_for_retry(
        self, error: ModelAPIError, backoff: float,
    ) -> float:
        cap = max(self._retry_max_delay, self._retry_delay)
        wait = min(cap, backoff + random.uniform(0, backoff * 0.25))
        # Use the public normalized value rather than interpreting provider bodies.
        retry_after = error.retry_after
        if (
            isinstance(retry_after, (int, float))
            and not isinstance(retry_after, bool)
            and math.isfinite(retry_after)
            and retry_after >= 0
        ):
            wait = max(wait, retry_after)
        _logger.warning("model request retry backoff: model=%s delay_seconds=%s", self.model_name, wait)
        await asyncio.sleep(wait)
        if backoff == 0:
            return 0
        # Cap before multiplying so arbitrarily many attempts cannot overflow.
        next_backoff = cap if self._retry_backoff_factor >= cap / backoff else backoff * self._retry_backoff_factor
        return next_backoff

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if self._input_binding is not None:
            validate_provider_inputs(self._input_binding, messages)
        attempt = 0
        max_retries = self._request_retries(model_settings)
        backoff = self._retry_delay
        while True:
            try:
                return await self.wrapped.request(
                    messages,
                    model_settings,
                    model_request_parameters,
                )
            except ModelAPIError as error:
                if attempt >= max_retries or not _retryable_model_error(error):
                    raise
                attempt += 1
                _logger.warning(
                    "retrying model request: model=%s attempt=%s",
                    self.model_name,
                    attempt,
                )
                backoff = await self._wait_for_retry(error, backoff)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: "PydanticRunContext[object] | None" = None,
    ) -> AsyncGenerator[StreamedResponse, None]:
        if self._input_binding is not None:
            validate_provider_inputs(self._input_binding, messages)
        response = _RetryingStreamedResponse(
            self.wrapped, messages, model_settings, model_request_parameters, run_context,
            max_retries=self._request_retries(model_settings), initial_backoff=self._retry_delay,
            retryable=lambda error: _retryable_model_error(error, allow_stream_retry=True),
            wait=self._wait_for_retry, recorder=ModelClientRequestRecorder.current(),
        )
        try:
            await response.prime()
            yield response
        except BaseException as error:
            if not await response.aclose(error):
                raise
        else:
            await response.aclose()


def _retryable_model_error(error: ModelAPIError, *, allow_stream_retry: bool = False) -> bool:
    # Do not reinterpret an explicit permanent failure or an expired deadline
    # as a transient HTTP status, including quota errors carried by HTTP 429.
    if (isinstance(error, UnexpectedModelBehavior)
        or (error.in_stream and not allow_stream_retry)
        or _is_quota_error(error) or _is_context_window_error(error)
        or isinstance(error, sdk_errors.ModelRequestTimeout)):
        return False
    if isinstance(error, ModelHTTPError):
        return error.status_code in {408, 409, 429} or 500 <= error.status_code < 600
    return True


def _normalize_base_url(value: "str | None") -> "str | None":
    if value is None or not value.strip():
        return None
    parsed = urlsplit(value.strip())
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("model base_url port is invalid") from error
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("model base_url must be a clean absolute HTTP URL")
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit(
        (parsed.scheme.lower(), netloc, parsed.path.rstrip("/"), "", "")
    )
