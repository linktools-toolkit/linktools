#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime model request failure classification and safe diagnostics."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from pydantic import ValidationError
from pydantic_ai.exceptions import (
    ConcurrencyLimitExceeded,
    ContentFilterError,
    FallbackExceptionGroup,
    RunCancelled,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.usage import UsageLimitExceeded

from ..core import JsonValue
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..model import model_binding_error, model_request_error as project_model_request_error
from ..model.messages import model_attempts_details, model_attempts_usage

if TYPE_CHECKING:
    from pydantic_ai.usage import RequestUsage
    from ..model import ModelStreamAttempt
    from ..observe.journal import ModelRequestFact


def fallback_error(error: BaseException) -> FallbackExceptionGroup | None:
    """Find native attempts retained by an explicit SDK exception cause."""
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, FallbackExceptionGroup):
            return error
        if error.__cause__ is None:
            return None
        error = error.__cause__
    return None


def failed_attempt_usage(error: BaseException | None) -> RequestUsage | None:
    group = fallback_error(error) if error is not None else None
    return model_attempts_usage(getattr(group, "attempts", None)) if group is not None else None


def model_request_error(
    error: Exception, *, content_omission_reason: str | None, fact: ModelRequestFact | None = None,
    stream_attempts: tuple[ModelStreamAttempt, ...] | None = None,
) -> Exception:
    """Apply request retention without attributing consumer errors to transport."""
    if isinstance(error, RunCancelled):
        return error
    group = fallback_error(error)
    if content_omission_reason is None and group is None and not stream_attempts:
        return error
    details: dict[str, JsonValue] = {}
    attempts = getattr(group, "attempts", None)
    if attempts is not None:
        details["failed_attempts"] = model_attempts_details(
            attempts, content_omission_reason=content_omission_reason,
        )
        if fact is not None:
            details["model_request_seq"] = fact.model_request_seq
            details["purpose"] = fact.purpose
    if stream_attempts:
        details["stream_attempt_seq"] = stream_attempts[-1].stream_attempt_seq
        details["stream_attempt_count"] = len(stream_attempts)
        if fact is not None:
            details["model_request_seq"] = fact.model_request_seq
    return project_model_request_error(
        error, content_omission_reason=content_omission_reason,
        code=ErrorCode(model_error_code(error)), safe_details=details,
    )


def _fallback_provider_only(error: BaseException) -> bool:
    if isinstance(error, FallbackExceptionGroup):
        return all(_fallback_provider_only(child) for child in error.exceptions)
    return isinstance(error, Exception) and model_binding_error(
        error, diagnostics=ErrorDiagnostics.from_exception(error, content_omission_reason="classification_only"),
    ) is not None


def model_error_cancelled(error: BaseException) -> bool:
    return isinstance(error, (asyncio.CancelledError, RunCancelled)) or (
        isinstance(error, AIError) and error.code is ErrorCode.EXECUTION_CANCELLED
    )


def model_error_code(error: Exception) -> str:
    if isinstance(error, AIError):
        return error.code.value
    if isinstance(error, FallbackExceptionGroup) and _fallback_provider_only(error):
        return ErrorCode.MODEL_API_ERROR.value
    if isinstance(error, UsageLimitExceeded):
        return ErrorCode.EXECUTION_USAGE_LIMIT_EXCEEDED.value
    if isinstance(error, RunCancelled):
        return ErrorCode.EXECUTION_CANCELLED.value
    if isinstance(error, ConcurrencyLimitExceeded):
        return ErrorCode.EXECUTION_CONCURRENCY_LIMIT_EXCEEDED.value
    if isinstance(error, ContentFilterError):
        return ErrorCode.MODEL_CONTENT_FILTERED.value
    provider_error = model_binding_error(
        error, diagnostics=ErrorDiagnostics.from_exception(error, content_omission_reason="classification_only"),
    )
    if provider_error is not None:
        return provider_error.code.value
    if isinstance(error, UnexpectedModelBehavior):
        return ErrorCode.MODEL_RESPONSE_INVALID.value
    if isinstance(error, ValidationError):
        return ErrorCode.OUTPUT_VALIDATION_FAILED.value
    if isinstance(error, UserError):
        return ErrorCode.INTERNAL_ERROR.value
    return ErrorCode.INTERNAL_ERROR.value


__all__ = [
    "failed_attempt_usage", "fallback_error", "model_error_cancelled", "model_error_code", "model_request_error",
]
