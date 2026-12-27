#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from linktools.ai import acp as adapter
from linktools.ai.core import Principal


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", ("unattached", "replaced_during_read", "connected"))
async def test_acp_load_does_not_read_older_pages_without_current_recipient(
    monkeypatch: pytest.MonkeyPatch, disconnect: str,
) -> None:
    schema = SimpleNamespace(**dict.fromkeys((
        "InitializeResponse", "AgentCapabilities", "SessionCapabilities", "SessionListCapabilities",
        "Implementation", "LoadSessionResponse", "UserMessageChunk", "TextContentBlock", "AgentMessageChunk",
    ), SimpleNamespace))
    monkeypatch.setattr(adapter, "_require_acp", lambda: (SimpleNamespace(PROTOCOL_VERSION=1), schema))
    principal = Principal("caller", "tenant")
    previous = SimpleNamespace(session_update=AsyncMock())
    replacement = SimpleNamespace(session_update=AsyncMock())

    async def session_detail(session_id, *, principal, cursor):
        assert session_id == "session" and principal == expected_principal
        if disconnect != "connected":
            assert cursor is None, "closed replay must not fetch older messages"
        if disconnect == "replaced_during_read":
            agent.on_connect(replacement)
        text = "latest" if cursor is None else "earliest"
        turn = SimpleNamespace(
            conversation_committed=True, process=(),
            user_input={"version": 1, "prompt": {"kind": "text", "text": text}},
            items=(),
        )
        page = SimpleNamespace(items=(turn,), next_cursor="older" if cursor is None else None)
        return SimpleNamespace(session=SimpleNamespace(cwd=None), timeline=page)

    expected_principal = principal
    agent = adapter.ACPAgent(SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False),
                                             history=SimpleNamespace(session_detail=session_detail)),
                             principal=principal)
    if disconnect != "unattached":
        agent.on_connect(previous)
    await agent.initialize(1)
    await agent.load_session(".", "session")
    if disconnect == "connected":
        assert [call.args[1].content.text for call in previous.session_update.await_args_list] == [
            "earliest", "latest",
        ]
    else:
        previous.session_update.assert_not_awaited()
    replacement.session_update.assert_not_awaited()
