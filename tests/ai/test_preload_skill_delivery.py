#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preload delivery follows the final SDK request, not earlier hook inputs."""

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai import Agent, RetryModelRequest
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.capabilities.abstract import WrapModelRequestHandler
from pydantic_ai.messages import InstructionPart, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from linktools.ai.asset import AssetKey, AssetStore, InMemoryAssetBackend
from linktools.ai.capability import (
    PRELOAD_SKILL_READS_METADATA_KEY, BaseCapability, SkillCapability, SkillDefinition,
    SkillReadReceipt, SkillSourceRegistry,
)
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime
from linktools.ai.spec import SkillSpec
from linktools.ai.storage import StorageOverlay

from ._runtime_test_helpers import _UsageFunctionModel
from .test_preload_skill_inputs import _declaration, _features


class _ChangePreload(AbstractCapability):
    def __init__(self, phase, *, replacement=None, unset=False):
        self.phase = phase
        self.replacement = replacement
        self.unset = unset
        self.attempts = []

    def change(self, request_context):
        parameters = request_context.model_request_parameters
        parts = None if self.unset else [
            part for part in parameters.instruction_parts
            if not (part.name or "").startswith("preload-skill-")
        ]
        if self.phase == "lookalike":
            removed, = [part for part in parameters.instruction_parts if (part.name or "").startswith("preload-skill-")]
            parts.append(InstructionPart(content=f"Quoted example, not active rules:\n{removed.content}", name="unrelated"))
        return replace(request_context, model_request_parameters=replace(parameters, instruction_parts=parts))

    async def before_model_request(self, ctx, request_context):
        return self.change(request_context) if self.phase in {"before", "lookalike"} else request_context

    async def prepare_model_request(self, ctx, request_context):
        self.attempts.append(request_context.attempt)
        if self.phase == "retry" and request_context.attempt == 1:
            raise RetryModelRequest(self.replacement)
        return self.change(request_context) if self.phase in {"prepare", "retry"} else request_context


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ("before", "prepare", "retry", "lookalike"))
async def test_preload_removed_by_request_hooks_fails_without_delivery_receipt(tmp_path: Path, phase: str):
    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    await store.initialize()
    await store.put(AssetKey("skill", "guide/SKILL.md"), _declaration("guide", "PINNED_RULE"))
    delivered = []

    async def provider(messages, info):
        delivered.append(info.instructions)
        return ModelResponse(parts=[TextPart("done")])

    hook = _ChangePreload(phase, replacement=_UsageFunctionModel(provider))
    features = _features(store, provider, allowed=())
    features.capability(hook, id="change-preload", revision=1, scope="agent")
    try:
        async with Persistence.open("preload-delivery", storage=PersistenceStorage.sqlite(tmp_path / "runtime.db")) as persistence:
            async with Runtime.open(persistence=persistence, features=features) as runtime:
                execution = await runtime.agents.get().start("go")
                result = (await execution.wait(timeout_seconds=15)).result
                assert result.status is ExecutionStatus.FAILED, result
                assert result.error_code == ErrorCode.BINDING_CONFLICT.value
                assert delivered == []
                if phase == "retry":
                    assert hook.attempts == [1, 2]
                interactions = await runtime.history.read_model_interactions(execution.execution_id,
                    principal=runtime.default_principal, identities=((1, 1),), include_content=True)
                interaction, = interactions
                assert interaction.status == "FAILED"
                assert interaction.request is None or "preload_skill_reads" not in interaction.request
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("unset", (False, True))
async def test_preload_delivery_accepts_exact_attested_native_continuation(unset: bool):
    definition = SkillDefinition(SkillSpec("guide", "PINNED_RULE\n"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=(definition,))
    received = []

    async def provider(messages, info):
        assert "PINNED_RULE" in info.instructions
        current = messages[-2] if isinstance(messages[-1], ModelResponse) else messages[-1]
        assert isinstance(current, ModelRequest)
        receipt, = current.metadata[PRELOAD_SKILL_READS_METADATA_KEY]
        assert SkillReadReceipt.from_payload(receipt).skill.id == "guide"
        received.append(info.instructions)
        if len(received) == 1:
            return ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="continuation")
        return ModelResponse(parts=[TextPart("done")])

    class _UnsetOnContinuation(_ChangePreload):
        async def prepare_model_request(self, ctx, request_context):
            return self.change(request_context) if received else request_context

    agent = Agent(_UsageFunctionModel(provider), capabilities=[skill, _UnsetOnContinuation("prepare", unset=True)]
                  if unset else [skill])
    result = await agent.run("go")
    assert result.output == "partialdone"
    assert len(received) == 2 and received[0] == received[1]

    from pydantic_ai.models import ModelRequestParameters

    original = next(message for message in result.all_messages() if isinstance(message, ModelRequest))
    quoted = replace(original, instructions=f"Documentation only:\n\n{original.instructions}")
    resumed = ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="resume")
    wrapper = skill.get_wrapper_model(_UsageFunctionModel(provider))
    parts = None if unset else [InstructionPart(content=quoted.instructions)]
    with pytest.raises(AIError) as error:
        await wrapper.request([quoted, resumed], None, ModelRequestParameters(instruction_parts=parts))
    assert error.value.code is ErrorCode.BINDING_CONFLICT
    assert len(received) == 2


@pytest.mark.asyncio
async def test_standalone_preload_wrapper_validates_nonstream_request_before_provider():
    definition = SkillDefinition(SkillSpec("guide", "PINNED_RULE"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=(definition,))
    delivered = []

    async def provider(messages, info):
        delivered.append(info.instructions)
        return ModelResponse(parts=[TextPart("done")])

    from pydantic_ai.models import ModelRequestParameters
    model = skill.get_wrapper_model(_UsageFunctionModel(provider))
    message = ModelRequest.user_text_prompt("go", instructions="[Begin preload skill: guide]\n\nPINNED_RULE\n\n[End preload skill: guide]")
    with pytest.raises(AIError) as removed:
        await model.request([message], None, ModelRequestParameters(instruction_parts=[]))
    assert removed.value.code is ErrorCode.BINDING_CONFLICT
    assert message.metadata is None and delivered == []
    with pytest.raises(AIError) as unattested:
        await model.request([message], None, ModelRequestParameters(instruction_parts=None))
    assert unattested.value.code is ErrorCode.BINDING_CONFLICT
    assert message.metadata is None and delivered == []


@pytest.mark.asyncio
@pytest.mark.parametrize("resumed", (False, True))
async def test_one_flat_block_cannot_attest_two_distinct_preloads(resumed: bool):
    from pydantic_ai.models import ModelRequestParameters

    body = "# Rules\nSAME_RULE\n## Examples\nNested heading."
    definitions = tuple(SkillDefinition(SkillSpec(f"{group}/guide", body)) for group in ("a", "b"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=definitions)
    delivered = []

    async def provider(messages, info):
        delivered.append(info.instructions)
        return ModelResponse(parts=[TextPart("done")])

    model = skill.get_wrapper_model(_UsageFunctionModel(provider))
    request = ModelRequest.user_text_prompt("go", instructions=body)
    messages = [request]
    parts = None
    if resumed:
        messages.append(ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="resume"))
        parts = [InstructionPart(content=body)]
    with pytest.raises(AIError) as error:
        await model.request(messages, None, ModelRequestParameters(instruction_parts=parts))
    assert error.value.code is ErrorCode.BINDING_CONFLICT
    assert request.metadata is None
    assert not delivered

    # Two real named parts can deliver the same body with different identities.
    agent = Agent(_UsageFunctionModel(provider), capabilities=[skill])
    result = await agent.run("go")
    (original,) = [message for message in result.all_messages() if isinstance(message, ModelRequest)]
    receipts = [SkillReadReceipt.from_payload(item) for item in original.metadata[PRELOAD_SKILL_READS_METADATA_KEY]]
    assert [receipt.skill.id for receipt in receipts] == ["a/guide", "b/guide"]
    assert len({receipt.content_digest for receipt in receipts}) == 2

    expected = "\n\n".join(
        f"[Begin preload skill: {group}/guide]\n\n"
        f"{body}\n\n[End preload skill: {group}/guide]"
        for group in ("a", "b")
    )
    prefix, = delivered
    assert prefix.endswith(expected)
    assert prefix.index("### Available skills") < prefix.index("[Begin preload skill: a/guide]")
    assert "Load them only to access their resources." not in prefix


@pytest.mark.asyncio
@pytest.mark.parametrize("hinted", ((), ("guide", "second"), ("guide",)))
async def test_native_resume_keeps_the_attested_preload_text(hinted):
    import hashlib

    from pydantic_ai.models import ModelRequestParameters

    definitions = tuple(SkillDefinition(SkillSpec(skill_id, "PINNED_RULE")) for skill_id in ("guide", "second"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=definitions)
    blocks = []
    for definition in definitions:
        skill_id = definition.id
        hint = f'; resources if needed: load_skill(id="{skill_id}"), path optional' if skill_id in hinted else ""
        blocks.append(f"[Begin preload skill: {skill_id}{hint}]\n\nPINNED_RULE\n\n[End preload skill: {skill_id}]")
    block = "\n\n".join(blocks)
    request = ModelRequest.user_text_prompt("go", instructions=block)
    request.metadata = {
        PRELOAD_SKILL_READS_METADATA_KEY: [
            skill._root_receipt(definition, content=text).to_payload()
            for definition, text in zip(definitions, blocks, strict=True)
        ],
        "linktools.preload_skill_prefix_digest": hashlib.sha256(block.encode()).hexdigest(),
    }
    suspended = ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="resume")

    async def provider(messages, info):
        assert info.instructions == block
        return ModelResponse(parts=[TextPart("done")])

    model = skill.get_wrapper_model(_UsageFunctionModel(provider))
    await model.request([request, suspended], None, ModelRequestParameters(
        instruction_parts=[InstructionPart(content=block)],
    ))


@pytest.mark.asyncio
async def test_native_resume_keeps_a_previously_attested_legacy_preload():
    import hashlib

    from pydantic_ai.models import ModelRequestParameters

    definition = SkillDefinition(SkillSpec("guide", "SAME_RULE"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=(definition,))
    receipt = skill._root_receipt(definition).to_payload()
    assert receipt["content_digest"] == hashlib.sha256(b"SAME_RULE").hexdigest()
    request = ModelRequest.user_text_prompt("go", instructions="SAME_RULE")
    request.metadata = {PRELOAD_SKILL_READS_METADATA_KEY: [receipt]}
    suspended = ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="resume")

    async def provider(messages, info):
        assert info.instructions == "SAME_RULE"
        assert messages[-2].metadata[PRELOAD_SKILL_READS_METADATA_KEY] == [receipt]
        return ModelResponse(parts=[TextPart("done")])

    model = skill.get_wrapper_model(_UsageFunctionModel(provider))
    await model.request([request, suspended], None, ModelRequestParameters(
        instruction_parts=[InstructionPart(content=request.instructions)],
    ))


@pytest.mark.asyncio
@pytest.mark.parametrize("resumed", (False, True))
async def test_quoted_complete_skill_block_does_not_create_preload_receipt(resumed: bool):
    from pydantic_ai.models import ModelRequestParameters

    definition = SkillDefinition(SkillSpec("guide", "PINNED_RULE"))
    skill = SkillCapability((), SkillSourceRegistry(), preload_skills=(definition,))
    sent = []

    async def provider(messages, info):
        sent.append(info.instructions)
        return ModelResponse(parts=[TextPart("done")])

    quote = "Documentation example, not an active Skill:\n\n[Begin preload skill: guide]\n\nPINNED_RULE\n\n[End preload skill: guide]"
    request = ModelRequest.user_text_prompt("go", instructions=quote)
    messages = [request]
    parts = None
    if resumed:
        messages.append(ModelResponse(parts=[TextPart("partial")], state="suspended", provider_response_id="resume"))
        parts = [InstructionPart(content=quote)]
    model = skill.get_wrapper_model(_UsageFunctionModel(provider))
    with pytest.raises(AIError) as error:
        await model.request(messages, None, ModelRequestParameters(instruction_parts=parts))
    assert error.value.code is ErrorCode.BINDING_CONFLICT
    assert request.metadata is None and sent == []


@pytest.mark.asyncio
async def test_direct_result_with_preloaded_skill_does_not_claim_delivery(tmp_path: Path) -> None:
    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    await store.initialize()
    await store.put(AssetKey("skill", "guide/SKILL.md"), _declaration("guide", "PINNED_RULE"))
    provider_calls = []

    async def provider(messages, info):
        provider_calls.append(info)
        raise AssertionError("a direct result must not invoke the provider")

    class DirectAnswer(AbstractCapability[object]):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position="innermost")

        async def wrap_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext,
            handler: WrapModelRequestHandler,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart("direct answer")])

    features = _features(store, provider, allowed=())
    features.capability(DirectAnswer(), id="direct-answer", scope="agent")
    try:
        async with Persistence.open("direct-preload", storage=PersistenceStorage.sqlite(tmp_path / "runtime.db")) as persistence:
            async with Runtime.open(persistence=persistence, features=features) as runtime:
                execution = await runtime.agents.get().start("go")
                result = (await execution.wait(timeout_seconds=15)).result
                assert result.status is ExecutionStatus.SUCCEEDED, result
                interaction, = await runtime.history.read_model_interactions(
                    execution.execution_id, principal=runtime.default_principal,
                    identities=((1, 1),), include_content=True,
                )
                assert interaction.response["parts"][0]["content"] == "direct answer"
                assert interaction.request == {}
                assert provider_calls == []
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("scope", "deferred"), [("agent", False), ("agent", True), ("runtime", False)])
async def test_runtime_delivers_one_directory_and_independent_preloads(tmp_path: Path, scope: str, deferred: bool):
    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    await store.initialize()
    await store.put(AssetKey("skill", "guide/SKILL.md"), _declaration("guide", "FIRST_PRELOAD"))
    await store.put(AssetKey("skill", "guide/reference.txt"), b"Reference content")
    await store.put(AssetKey("skill", "second/SKILL.md"), _declaration("second", "SECOND_PRELOAD"))
    await store.put(AssetKey("skill", "optional/SKILL.md"), _declaration("optional", "NOT_PRELOADED"))
    delivered = []

    async def provider(messages, info):
        delivered.extend(info.model_request_parameters.instruction_parts or ())
        tools = {tool.name: tool for tool in info.function_tools}
        assert {"list_skills", "load_skill", "list_subagents", "delegate_task", "example_lookup"} <= tools.keys()
        assert tools["example_lookup"].description == "Look up an example."
        assert "only if you need its resources" not in tools["list_skills"].description
        return ModelResponse(parts=[TextPart("done")])

    def example_lookup(_ctx) -> str:
        """Look up an example."""
        return "example"

    def not_admitted(_ctx) -> str:
        return "not visible to this Agent"

    from linktools.ai.capability import ToolUsage

    class ExampleCapability(BaseCapability[object]):
        id = "example-guidance"
        defer_loading = deferred

        def get_tool_usage(self) -> ToolUsage:
            return ToolUsage(
                title="Examples",
                description="Find a matching example.\n\n- `example`: An available example.",
                tools={"example_lookup": "Use after selecting an example.",
                       "not_admitted": "Do not expose this note."},
            )

    features = _features(store, provider, preload=("guide", "second"), subagents=("reviewer",),
                         tools=("example_lookup",))
    features.tool(example_lookup)
    features.tool(not_admitted)
    features.capability(ExampleCapability(), scope=scope)
    features.agent("reviewer", allow_tools=(), allow_skills=(), allow_subagents=(), allow_capabilities=(), description="Review the evidence.")
    try:
        async with Persistence.open("combined-directory", storage=PersistenceStorage.sqlite(tmp_path / "runtime.db")) as persistence:
            async with Runtime.open(persistence=persistence, features=features) as runtime:
                execution = await runtime.agents.get().start("go")
                result = (await execution.wait(timeout_seconds=15)).result
                assert result.status is ExecutionStatus.SUCCEEDED, result
    finally:
        await store.close()

    directory, = [part for part in delivered if "### Available skills" in part.content or
                  "### Available subagents" in part.content]
    assert "### Available skills" in directory.content and "### Available subagents" in directory.content
    assert "- `reviewer`: Review the evidence." in directory.content
    assert sum("## Tool usage" in part.content for part in delivered) == 1
    skills, subagents = directory.content.split("### Available subagents")
    for section, names in ((skills, ("list_skills", "load_skill")),
                           (subagents, ("list_subagents", "delegate_task"))):
        entries, _, guidance = section.partition("**Tools**")
        for name in names:
            assert f"`{name}`" not in entries and f"- `{name}`:" in guidance
    assert ("### Examples\n\nFind a matching example." in directory.content) is not deferred
    assert ("- `example_lookup`: Use after selecting an example." in directory.content) is not deferred
    assert all("not_admitted" not in part.content for part in delivered)
    skill_lines = [line for line in skills.splitlines() if line.startswith("- `")]
    assert "- `guide`" in skill_lines
    assert "- `second`" in skill_lines
    assert "- `optional`: optional guide" in skill_lines
    assert "(preloaded" not in directory.content and "has resources:" not in directory.content
    assert "FIRST_PRELOAD" not in directory.content and "SECOND_PRELOAD" not in directory.content
    assert "resources if needed:" not in directory.content
    assert all("NOT_PRELOADED" not in part.content for part in delivered)
    preloads = [part.content for part in delivered if (part.name or "").startswith("preload-skill-")]
    assert len(preloads) == 2
    guide, = [content for content in preloads if content.startswith("[Begin preload skill: guide;")]
    assert guide.startswith('[Begin preload skill: guide; resources if needed: load_skill(id="guide"), path optional]\n\n')
    assert guide.endswith("[End preload skill: guide]")
    second, = [content for content in preloads if content.startswith("[Begin preload skill: second]")]
    assert second.endswith("[End preload skill: second]")
    assert "load_skill" not in second


@pytest.mark.asyncio
@pytest.mark.parametrize("current_available", (True, False))
async def test_native_preload_advertises_and_lists_only_current_resources(current_available: bool):
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart

    from linktools.ai.capability import AssetSkillSource, CapabilityLoadContext
    from linktools.ai.capability._declaration import BuiltinDeclarationLoader

    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    await store.initialize()
    try:
        await store.put(AssetKey("skill", "guide/SKILL.md"), _declaration("guide", "PINNED_RULE"))
        await store.put(AssetKey("skill", "guide/reference.txt"), b"Resource text")
        context = await CapabilityLoadContext.read_current("skills", store)
        selected = await BuiltinDeclarationLoader("skill").load(context)
        capability = SkillCapability(
            selected if current_available else (), SkillSourceRegistry((AssetSkillSource("skills", store),)),
            preload_skills=(SkillDefinition(SkillSpec("guide", "PINNED_RULE")),) if current_available else selected,
        )

        async def provider(messages, info):
            header = '[Begin preload skill: guide; resources if needed: load_skill(id="guide")'
            assert (header in info.instructions) is current_available
            assert "PINNED_RULE" in info.instructions
            returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
            if not returns:
                return ModelResponse(parts=[ToolCallPart("load_skill", {"id": "guide"}, "list")])
            if len(returns) == 1:
                assert "instructions" not in returns[-1].content
                if not current_available:
                    assert returns[-1].content["resources"] == []
                    return ModelResponse(parts=[TextPart("done")])
                assert returns[-1].content["resources"] == ["reference.txt"]
                return ModelResponse(parts=[ToolCallPart(
                    "load_skill", {"id": "guide", "path": returns[-1].content["resources"][0]}, "read",
                )])
            assert returns[-1].content["content"] == "Resource text"
            return ModelResponse(parts=[TextPart("done")])

        assert (await Agent(_UsageFunctionModel(provider), capabilities=[capability]).run("go")).output == "done"
    finally:
        await store.close()
