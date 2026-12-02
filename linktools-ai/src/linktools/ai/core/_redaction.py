#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured redaction at observation and error boundaries."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from ..errors import AIError, ErrorCode, SafeError
from ._ids import canonical_sha256
from ._json import JsonValue


class RedactionClass(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    PUBLIC = "PUBLIC"
    IDENTIFIER = "IDENTIFIER"
    SENSITIVE = "SENSITIVE"
    SECRET = "SECRET"
    MODEL_REASONING = "MODEL_REASONING"


@dataclass(frozen=True, slots=True)
class RedactedValue:
    value: JsonValue
    redacted: bool


class RedactionPolicy(Protocol):
    def redact(self, value: JsonValue, *, classification: RedactionClass) -> RedactedValue: ...
    def safe_error(self, error: BaseException, *, operation_id: str) -> SafeError: ...


class StructuredRedactor:
    def redact(self, value: JsonValue, *, classification: RedactionClass) -> RedactedValue:
        try:
            if classification is RedactionClass.MODEL_REASONING:
                return RedactedValue(None, True)
            if classification is RedactionClass.SECRET:
                return RedactedValue("<redacted>", True)
            if classification is RedactionClass.SENSITIVE:
                return RedactedValue(_redact_nested(value, set()), True)
            return RedactedValue(value, False)
        except AIError:
            raise
        except Exception as error:
            raise AIError(
                ErrorCode.REDACTION_FAILED,
                safe_details={"phase": "structured_redaction", "reason": "sensitive_value_traversal_failed"},
            ) from error

    def safe_error(self, error: BaseException, *, operation_id: str) -> SafeError:
        if isinstance(error, AIError):
            return error.to_safe_error(operation_id=operation_id)
        return SafeError(
            ErrorCode.INTERNAL_ERROR.value,
            "INTERNAL",
            False,
            operation_id,
            {},
            canonical_sha256({"type": type(error).__name__}),
        )


def _redact_nested(value: JsonValue, seen: set[int]) -> JsonValue:
    if isinstance(value, dict):
        marker = id(value)
        if marker in seen:
            raise AIError(
                ErrorCode.REDACTION_FAILED,
                safe_details={"phase": "structured_redaction", "reason": "cyclic_sensitive_value"},
            )
        seen.add(marker)
        result = {str(key): _redact_nested(item, seen) for key, item in value.items()}
        seen.remove(marker)
        return result
    if isinstance(value, list):
        marker = id(value)
        if marker in seen:
            raise AIError(
                ErrorCode.REDACTION_FAILED,
                safe_details={"phase": "structured_redaction", "reason": "cyclic_sensitive_value"},
            )
        seen.add(marker)
        result = [_redact_nested(item, seen) for item in value]
        seen.remove(marker)
        return result
    return "<redacted>"


__all__ = ["RedactedValue", "RedactionClass", "RedactionPolicy", "StructuredRedactor"]
