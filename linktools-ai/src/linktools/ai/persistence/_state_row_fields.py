#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Decode ordinary SQL StateStore row fields without issuing SQL or altering row identity."""

from datetime import datetime, timezone

from ..errors import AIError, ErrorCode


def _row_subject_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, bytes):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "subject_id_not_bytes"},
        )
    return value.decode("utf-8")


def _row_nonnegative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "nonnegative_integer_invalid"},
        )
    return value


def _row_string(value: object) -> str:
    if not isinstance(value, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "string_field_invalid"},
        )
    return value


def _row_optional_string(value: object) -> str | None:
    return None if value is None else _row_string(value)


def _row_bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "boolean_field_invalid"},
        )
    return value


def _row_mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "mapping_field_invalid"},
        )
    return value


def _datetime_or_none(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "datetime_text_invalid"},
            ) from error
    if not isinstance(value, datetime):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "datetime_field_invalid"},
        )
    return (value.astimezone(timezone.utc) if value.tzinfo is not None
            else value.replace(tzinfo=timezone.utc))
