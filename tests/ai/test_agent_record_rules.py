#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Named recording rules share a tool but never write each other's fields."""

import pytest

from linktools.ai.core import ExecutionStatus, JsonValue
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.agent import AgentRecordRule
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.spec import AgentRecordRef


def _append_ref(value: JsonValue, result: JsonValue) -> JsonValue:
    assert isinstance(value, list) and isinstance(result, dict)
    return [*value, result["ref"]]


def _increment(value: JsonValue, result: JsonValue) -> JsonValue:
    assert isinstance(value, int) and isinstance(result, dict)
    return value + 1


def test_same_tool_records_independent_fields_and_filters_only_at_handoff() -> None:
    features = RuntimeFeatures()
    features.record(AgentRecordRule(
        id="refs", schema={"type": "array", "items": {"type": "string"}},
        initial=[], on_committed={"save": _append_ref},
    ))
    features.record(AgentRecordRule(
        id="counts", revision=2, schema={"type": "integer"}, initial=0, on_committed={"save": _increment},
    ))
    assert features.bind_recording({}) is None
    selected = features.bind_recording({
        "refs": AgentRecordRef("refs", return_on=("failed",)),
        "count": AgentRecordRef("counts", revision=2),
    })
    assert selected is not None and selected.matches("save") and not selected.matches("search")
    start = selected.initial()
    fact = {"ref": "demo"}
    update = selected.prepare_update("save", fact)
    fact["ref"] = "changed before settlement"
    saved = update(start)
    assert start == {"refs": [], "count": 0}
    assert saved == {"refs": ["demo"], "count": 1}
    assert selected.receipt(ExecutionStatus.SUCCEEDED, saved) == {"data": {"count": 1}}
    assert selected.receipt(ExecutionStatus.FAILED, saved) == {"data": saved}
    assert selected.receipt(ExecutionStatus.FAILED, None) == {"data": None}


def test_recorded_field_does_not_use_a_different_revision_if_missing() -> None:
    with pytest.raises(AIError) as caught:
        RuntimeFeatures().bind_recording({"refs": AgentRecordRef("refs", revision=2)})
    assert caught.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID


def test_a_bad_update_does_not_remove_other_confirmed_fields() -> None:
    features = RuntimeFeatures()
    features.record(AgentRecordRule(
        id="refs", schema={"type": "array", "items": {"type": "string"}},
        initial=[], on_committed={"save": _append_ref},
    ))
    features.record(AgentRecordRule(
        id="counts", schema={"type": "integer"}, initial=0, on_committed={"save": _increment},
    ))
    selected = features.bind_recording({"refs": AgentRecordRef("refs"), "count": AgentRecordRef("counts")})
    assert selected is not None
    observed = selected.prepare_update("save", {"ref": 1})(selected.initial())
    assert observed == {"refs": None, "count": 1}
    assert selected.receipt(ExecutionStatus.FAILED, observed) == {"data": observed}
