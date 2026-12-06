#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.spec import AgentRecordRef, AgentSpec, AgentSpecAdapter, AgentSpecCodec


def test_agent_markdown_binds_multiple_records_at_exact_revisions() -> None:
    spec = AgentSpecAdapter().decode_markdown(
        b"""---
id: audit
record:
  analysis_refs:
    id: saved_analyses
    report: [failed]
  counts:
    id: audit_counts
    revision: 2
---
Audit every artifact.
""",
        logical_id="audit",
    )
    assert dict(spec.record) == {
        "analysis_refs": AgentRecordRef("saved_analyses", report=("failed",)),
        "counts": AgentRecordRef("audit_counts", revision=2),
    }
    codec = AgentSpecCodec()
    assert codec.to_contract_payload(spec)["record"] == {
        "analysis_refs": {"id": "saved_analyses", "revision": 1, "report": ["failed"]},
        "counts": {
            "id": "audit_counts",
            "revision": 2,
            "report": ["succeeded", "failed", "cancelled"],
        },
    }
    assert codec.decode(codec.encode(spec)) == spec


def test_unconfigured_agent_record_does_not_expand_the_durable_contract() -> None:
    codec = AgentSpecCodec()
    spec = AgentSpec("audit")
    assert not spec.record
    assert "record" not in codec.to_contract_payload(spec)
    assert codec.encode(AgentSpec("audit", record={})) == codec.encode(spec)


def test_agent_markdown_rejects_duplicate_record_fields_before_yaml_overwrites() -> None:
    with pytest.raises(AIError) as error:
        AgentSpecAdapter().decode_markdown(
            b"""---
record:
  refs: {id: first}
  refs: {id: second}
---
Audit.
""",
            logical_id="audit",
        )
    assert error.value.code is ErrorCode.OUTPUT_CONTRACT_INVALID


@pytest.mark.parametrize("rule", [{"id": "rule", "revision": None}, {"id": "rule", "report": ["running"]}])
def test_agent_record_rejects_malformed_explicit_config(rule: dict[str, object]) -> None:
    with pytest.raises(AIError) as error:
        AgentSpecAdapter().from_mapping({"record": {"refs": rule}}, logical_id="audit")
    assert error.value.code is ErrorCode.OUTPUT_CONTRACT_INVALID


def test_binding_digest_pins_record_rules_and_their_handoff_policy() -> None:
    from linktools.ai.agent import AgentBindingContract

    def bind(record: dict[str, AgentRecordRef]) -> AgentBindingContract:
        return AgentBindingContract(
            agent_spec=AgentSpec("audit", tool_retries=0, output_retries=0, record=record),
            model_contract={},
            selected=(),
            subagents=(),
            output_mode="text",
            output_schema={},
        )

    ordinary = bind({})
    recorded = bind({"refs": AgentRecordRef("saved_analyses")})
    failed_only = bind({"refs": AgentRecordRef("saved_analyses", report=("failed",))})
    newer = bind({"refs": AgentRecordRef("saved_analyses", revision=2)})
    assert len({item.binding_digest for item in (ordinary, recorded, failed_only, newer)}) == 4
    assert AgentBindingContract.from_payload(failed_only.to_payload()).binding_digest == failed_only.binding_digest
