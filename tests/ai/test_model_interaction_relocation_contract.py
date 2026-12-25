#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resolved interaction relocation preserves order and validates evidence shape."""

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._model_interaction import ResolvedModelInteraction, pair_relocated_interactions
from linktools.ai.persistence.contracts import ModelInteractionRecord


@pytest.fixture
def interaction() -> ModelInteractionRecord:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return ModelInteractionRecord(
        agent_run_id="run", step_index=1, model_request_seq=1,
        purpose="agent", output_retry_index=None, model={"route_id": "synthetic"},
        request_context=None, request_envelope=None, response_context=None,
        status="CANCELLED", error_code=None, duration_ns=1, usage=None,
        started_at=now, finished_at=now,
    )


def test_relocated_interactions_preserve_sequence_and_observed_empty_evidence(
    interaction: ModelInteractionRecord,
) -> None:
    second = replace(interaction, model_request_seq=2, client_requests=(), stream_attempts=())
    resolved: tuple[ResolvedModelInteraction, ...] = (
        (None, None, None, None, None),
        (None, None, None, (), ()),
    )
    assert tuple(pair_relocated_interactions((interaction, second), resolved)) == (
        (interaction, resolved[0]),
        (second, resolved[1]),
    )


@pytest.mark.parametrize("case,reason", (
    ("count", "relocated_interaction_count_mismatch"),
    ("client-presence", "relocated_client_request_presence_mismatch"),
    ("stream-presence", "relocated_stream_response_count_mismatch"),
    ("stream-count", "relocated_stream_response_count_mismatch"),
))
def test_relocation_rejects_incompatible_evidence_shape(
    interaction: ModelInteractionRecord, case: str, reason: str,
) -> None:
    resolved: tuple[ResolvedModelInteraction, ...]
    if case == "count":
        resolved = ()
    elif case == "client-presence":
        # Client request evidence is checked before the simultaneously wrong stream evidence.
        resolved = ((None, None, None, (), ()),)
    elif case == "stream-presence":
        resolved = ((None, None, None, None, ()),)
    else:
        assert case == "stream-count"
        interaction = replace(interaction, stream_attempts=())
        resolved = ((None, None, None, None, (None,)),)
    with pytest.raises(AIError) as raised:
        tuple(pair_relocated_interactions((interaction,), resolved))
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {"phase": "step_archive", "reason": reason}


def test_relocation_checks_each_pair_when_reached_without_prevalidating_later_evidence(
    interaction: ModelInteractionRecord,
) -> None:
    second = replace(interaction, model_request_seq=2, stream_attempts=())
    resolved: tuple[ResolvedModelInteraction, ...] = (
        (None, None, None, None, None),
        (None, None, None, None, (None,)),
    )
    pairs = pair_relocated_interactions((interaction, second), resolved)
    assert next(pairs) == (interaction, resolved[0])
    with pytest.raises(AIError) as raised:
        next(pairs)
    assert raised.value.safe_details == {
        "phase": "step_archive", "reason": "relocated_stream_response_count_mismatch",
    }
