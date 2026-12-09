#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest

from linktools.ai.spec import AgentSpec, AgentSpecAdapter, AgentSpecCodec


def test_typed_subagent_contract_round_trips_from_markdown() -> None:
    spec = AgentSpecAdapter().decode_markdown(
        b"""---
input_schema:
  type: object
  properties:
    document_id:
      type: string
      description: ID returned by the document listing.
  required: [document_id]
output_schema:
  type: object
  properties:
    summary: {type: string}
  required: [summary]
---
Summarize the document.
""",
        logical_id="summarize_document",
    )
    codec = AgentSpecCodec()
    assert spec.input_schema == {
        "type": "object",
        "properties": {
            "document_id": {
                "type": "string",
                "description": "ID returned by the document listing.",
            },
        },
        "required": ["document_id"],
        "additionalProperties": False,
    }
    assert codec.decode(codec.encode(spec)) == spec
    assert "input_schema" not in codec.to_contract_payload(AgentSpec("summarize_document"))


def test_subagent_input_cannot_override_task_argument() -> None:
    with pytest.raises(ValueError, match="without id, task or files"):
        AgentSpec("summarize_document", input_schema={
            "type": "object",
            "properties": {"task": {"type": "string"}},
        })


def test_binding_pins_structured_input_contract() -> None:
    from linktools.ai.agent import AgentBindingContract

    def bind(required: str) -> AgentBindingContract:
        return AgentBindingContract(
            agent_spec=AgentSpec(
                "summarize_document", tool_retries=0, output_retries=0,
                input_schema={
                    "type": "object",
                    "properties": {"document_id": {"type": "string"}, "page": {"type": "integer"}},
                    "required": [required],
                },
            ),
            model_contract={},
            selected=(),
            subagents=(),
            output_mode="text",
            output_schema={},
        )

    first, second = bind("document_id"), bind("page")
    assert first.binding_digest != second.binding_digest
    assert AgentBindingContract.from_payload(first.to_payload()).binding_digest == first.binding_digest


@pytest.mark.parametrize("rule", [
    {"maxProperties": 1}, {"allOf": [{"required": ["document_id"]}]},
    {"dependentRequired": {"document_id": ["page"]}},
])
def test_input_schema_does_not_silently_drop_root_constraints(rule) -> None:
    with pytest.raises(ValueError, match="unsupported root keywords"):
        AgentSpec("summarize_document", input_schema={
            "type": "object", "properties": {"document_id": {"type": "string"}}, **rule,
        })
