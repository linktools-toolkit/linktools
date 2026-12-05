#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LinkTools-owned signals raised by model-visible function tools."""

from ..core import JsonValue, canonical_json_bytes, normalize_json_value

_MAX_MESSAGE_LENGTH = 2048
_MAX_FAILURE_DETAILS_BYTES = 64 * 1024


def _validate_message(message: str) -> str:
    if (
        not isinstance(message, str)
        or not message.strip()
        or len(message) > _MAX_MESSAGE_LENGTH
    ):
        raise ValueError("tool call signal message must be a non-empty short string")
    return message


class ToolCallRetry(Exception):
    """Ask the model to revise and retry the current tool call."""

    def __init__(self, message: str) -> None:
        self.message = _validate_message(message)
        super().__init__(self.message)


class ToolCallFailed(Exception):
    """Report the current tool call as failed and let the model adapt."""

    def __init__(self, message: str, *, details: dict[str, JsonValue] | None = None) -> None:
        self.message = _validate_message(message)
        self.details: dict[str, JsonValue] | None = None
        if details is not None:
            normalized = normalize_json_value(details)
            if not isinstance(normalized, dict) or "error" in normalized:
                raise ValueError("tool failure details must be a JSON object without the reserved error field")
            if len(canonical_json_bytes(normalized)) > _MAX_FAILURE_DETAILS_BYTES:
                raise ValueError("tool failure details exceed the receipt limit")
            self.details = normalized or None
        super().__init__(self.message)

    @property
    def content(self) -> str | dict[str, JsonValue]:
        """Return the failure receipt without altering the diagnostic message."""
        return self.message if self.details is None else {"error": self.message, **self.details}


__all__ = ["ToolCallRetry", "ToolCallFailed"]
