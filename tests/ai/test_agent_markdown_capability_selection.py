#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest

from linktools.ai.spec import AgentSpecAdapter, AgentSpecCodec


@pytest.mark.parametrize(
    "configuration, expected",
    (
        (b"", ("*",)),
        (b"allow_capabilities: []\n", ()),
        (b"allow_capabilities: [host.lifecycle]\n", ("host.lifecycle",)),
    ),
)
def test_agent_markdown_preserves_capability_selection(configuration: bytes, expected: tuple[str, ...]) -> None:
    spec = AgentSpecAdapter().decode_markdown(
        b"---\nmodel: default\n" + configuration + b"---\nReview the input.\n",
        logical_id="reviewer",
    )
    assert spec.allow_capabilities == expected
    codec = AgentSpecCodec()
    assert codec.decode(codec.encode(spec)).allow_capabilities == expected
