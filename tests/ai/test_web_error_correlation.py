#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The public HTTP boundary correlates failures without logging request or SQL content."""

import asyncio
import json
import re
from collections.abc import AsyncIterator
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("starlette")

from linktools.ai.core import Principal
from linktools.ai.errors import AIError, ErrorCode, current_error_log_id
from linktools.ai.storage import create_sql_storage_context
from linktools.ai.web import create_app, _app
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.mark.asyncio
async def test_unexpected_http_failure_has_an_opaque_per_request_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_app, "environ", SimpleNamespace(debug=False))

    class History:
        has_turn_sessions = False
        tenant_id = "default"

        async def inspect_execution(self, execution_id: str, *, principal: object) -> None:
            await asyncio.sleep(0)
            raise RuntimeError(f"private exception for {execution_id}")

    app = create_app(history=History())
    # The default fail-fast ASGI transport must get the safe response without
    # the exception propagating to the ASGI server's unrestricted logger.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        replies = await asyncio.gather(*(
            client.get("/api/executions/private-path?marker=private-query") for _ in range(2)
        ))

    ids = [response.json()["operation_id"] for response in replies]
    assert ids[0] != ids[1]
    for reply, identity in zip(replies, ids, strict=True):
        assert reply.status_code == 500
        assert re.fullmatch("[0-9a-f]{32}", identity)
        assert reply.json() == {"error_code": "INTERNAL_ERROR", "operation_id": identity}
        assert f"operation_id={identity!r} correlation_id={identity}" in caplog.text
    assert "route=execution" in caplog.text
    assert "private" not in caplog.text
    assert current_error_log_id() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_id", [None, "explicit-operation"])
async def test_sql_and_typed_http_error_share_the_same_request_correlation(
    explicit_id: str | None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_app, "environ", SimpleNamespace(debug=False))
    engine = create_async_engine("sqlite+aiosqlite://")
    storage = create_sql_storage_context(engine)

    class History:
        has_turn_sessions = False
        tenant_id = "default"

        async def inspect_execution(self, execution_id: str, *, principal: object) -> None:
            try:
                async with storage.read_connection("test.history") as connection:
                    await connection.exec_driver_sql("select private_parameter from private_table")
            except DBAPIError as cause:
                raise AIError(
                    ErrorCode.STORAGE_UNAVAILABLE, "private error", operation_id=explicit_id,
                    safe_details={"phase": "history_read", "reason": "history_unavailable"},
                ) from cause

    app = create_app(history=History())
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            response = await client.get("/api/executions/private-path?marker=private-query")
    finally:
        await engine.dispose()

    assert response.status_code == 503
    details = response.json()
    assert details["code"] == "STORAGE_UNAVAILABLE"
    assert details["safe_details"] == {"phase": "history_read", "reason": "history_unavailable"}
    sql_logs = [record.getMessage() for record in caplog.records if "domain=test.history" in record.getMessage()]
    assert len(sql_logs) == 1
    matched = re.search(r"correlation_id='([0-9a-f]{32})'", sql_logs[0])
    assert matched
    correlation_id = matched[1]
    expected = explicit_id or correlation_id
    assert details["operation_id"] == expected
    assert f"operation_id={expected!r} correlation_id={correlation_id}" in caplog.text
    assert "phase=execution" in caplog.text
    assert "error_phase='history_read' reason='history_unavailable'" in caplog.text
    assert "private" not in caplog.text
    assert "private" not in response.text


@pytest.mark.asyncio
async def test_expected_denial_does_not_report_an_infrastructure_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_app, "environ", SimpleNamespace(debug=False))

    class History:
        has_turn_sessions = False
        tenant_id = "default"

        async def inspect_execution(self, execution_id: str, *, principal: object) -> None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})

    app = create_app(history=History())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        response = await client.get("/api/executions/private-path")

    assert response.status_code == 404
    assert response.json()["code"] == "AUTHORIZATION_DENIED"
    assert "Web request failed" not in caplog.text



@pytest.mark.asyncio
async def test_expected_session_denial_and_stream_infrastructure_failure_keep_safe_shapes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_app, "environ", SimpleNamespace(debug=False))

    async def watch(session_id: str, *, principal: Principal) -> AsyncIterator[object]:
        # An async generator can raise before yielding its initial snapshot.
        if session_id == "private-denied":
            raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})
        if session_id == "private-failed":
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE, "private stack message",
                safe_details={"phase": "session_watch", "reason": "storage_read_failed", "body": "private body",
                              "exception_type": "private malformed diagnostic value"},
            )
        yield None

    runtime = SimpleNamespace(
        history=None, default_principal=Principal("runtime", "default"),
        sessions=SimpleNamespace(_uses_turn_sessions=False, supports_turn_sessions=False, watch=watch),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(runtime=runtime)), base_url="http://127.0.0.1",
    ) as client:
        denied = await client.get("/api/session/events?session_id=private-denied")
        assert denied.text.splitlines()[:2] == [
            "event: session_error", 'data: {"error_code": "AUTHORIZATION_DENIED"}',
        ]
        assert "Web request failed" not in caplog.text
        failure = await client.get("/api/session/events?session_id=private-failed")

    assert failure.status_code == 200
    event, data, *_ = failure.text.splitlines()
    assert event == "event: session_error"
    payload = json.loads(data.removeprefix("data: "))
    assert re.fullmatch("[0-9a-f]{32}", payload["operation_id"])
    assert payload == {
        "error_code": "STORAGE_UNAVAILABLE", "operation_id": payload["operation_id"],
        "safe_details": {"phase": "session_watch", "reason": "storage_read_failed"},
    }
    assert f"operation_id={payload['operation_id']!r}" in caplog.text
    assert "private" not in caplog.text
    assert "private" not in failure.text
