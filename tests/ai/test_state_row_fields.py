#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQL state row field decoding preserves exact field types and diagnostics."""

from collections import UserDict
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._state_row_fields import (
    _datetime_or_none, _row_bool, _row_mapping, _row_nonnegative_int,
    _row_optional_string, _row_string, _row_subject_id,
)


@pytest.mark.parametrize("decode,value,expected", [
    (_row_subject_id, None, None),
    (_row_subject_id, b"", ""),
    (_row_subject_id, "数据".encode("utf-8"), "数据"),
    (_row_nonnegative_int, 0, 0),
    (_row_nonnegative_int, 7, 7),
    (_row_string, "", ""),
    (_row_string, "text", "text"),
    (_row_optional_string, None, None),
    (_row_optional_string, "", ""),
    (_row_bool, True, True),
    (_row_bool, False, False),
    (_row_mapping, {"data": [1, None]}, {"data": [1, None]}),
    (_datetime_or_none, None, None),
    (_datetime_or_none, datetime(2026, 1, 1, 8, tzinfo=timezone(timedelta(hours=8))),
     datetime(2026, 1, 1, tzinfo=timezone.utc)),
    (_datetime_or_none, datetime(2026, 1, 1), datetime(2026, 1, 1, tzinfo=timezone.utc)),
    (_datetime_or_none, "2026-01-01T00:00:00", datetime(2026, 1, 1, tzinfo=timezone.utc)),
    (_datetime_or_none, "2026-01-01T08:00:00+08:00", datetime(2026, 1, 1, tzinfo=timezone.utc)),
])
def test_state_row_field_decoder_preserves_values(
    decode: Callable[[object], object], value: object, expected: object,
) -> None:
    result = decode(value)
    assert type(result) is type(expected)
    assert result == expected
    if isinstance(expected, datetime):
        assert result.tzinfo is timezone.utc


@pytest.mark.parametrize("decode,value,reason", [
    (_row_subject_id, "text", "subject_id_not_bytes"),
    (_row_subject_id, bytearray(b"text"), "subject_id_not_bytes"),
    (_row_nonnegative_int, True, "nonnegative_integer_invalid"),
    (_row_nonnegative_int, -1, "nonnegative_integer_invalid"),
    (_row_nonnegative_int, 1.0, "nonnegative_integer_invalid"),
    (_row_nonnegative_int, "7", "nonnegative_integer_invalid"),
    (_row_string, None, "string_field_invalid"),
    (_row_optional_string, 3, "string_field_invalid"),
    (_row_bool, 0, "boolean_field_invalid"),
    (_row_bool, 1, "boolean_field_invalid"),
    (_row_mapping, [], "mapping_field_invalid"),
    (_row_mapping, UserDict({"data": 1}), "mapping_field_invalid"),
    (_datetime_or_none, "invalid timestamp", "datetime_text_invalid"),
    (_datetime_or_none, 1, "datetime_field_invalid"),
])
def test_state_row_field_decoder_preserves_integrity_diagnostic(
    decode: Callable[[object], object], value: object, reason: str,
) -> None:
    with pytest.raises(AIError) as caught:
        decode(value)
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert caught.value.safe_details == {"phase": "sql", "reason": reason}
    if reason == "datetime_text_invalid":
        assert isinstance(caught.value.__cause__, ValueError)


def test_state_row_subject_malformed_utf8_remains_a_decode_error() -> None:
    with pytest.raises(UnicodeDecodeError):
        _row_subject_id(b"\xff")
