#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest

from linktools.ai.acp import _acp_error
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model._errors import model_request_error


@pytest.mark.parametrize("code", [ErrorCode.INTERNAL_ERROR, ErrorCode.STORAGE_COMMIT_UNKNOWN])
def test_model_request_projection_replaces_filtered_context_with_safe_phase(code: ErrorCode) -> None:
    error = AIError(code, "private original message", safe_details={"body": "private payload"})
    projected = model_request_error(error, content_omission_reason=None, code=code)
    assert isinstance(projected, AIError)
    assert projected.code is code
    assert dict(projected.safe_details) == {"phase": "model_request"}
    assert "private" not in str(projected)


def test_acp_error_preserves_safe_envelope_without_copying_exception_message() -> None:
    acp = pytest.importorskip("acp")
    error = AIError(ErrorCode.INTERNAL_ERROR, "private original message")
    projected = _acp_error(acp, error, session_id="session", operation_id="operation")
    assert isinstance(projected, acp.RequestError)
    assert projected.code == -32603
    assert projected.data["code"] == "INTERNAL_ERROR"
    assert projected.data["operation_id"] == "operation"
    assert projected.data["safe_details"] == {}
    assert "private" not in str(projected.to_error_obj())
