#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution bindings and immutable payload bodies in the shared content archive."""

import json
from collections import Counter
from typing import Literal
from weakref import ref
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import replace

from ..core import JsonValue, canonical_json_bytes
from ..errors import AIError, ErrorCode
from ..storage import ObjectRef, StoredPayload
from ..execution import ExecutionRecord, ExecutionTimelineRecord, PendingToolContinuation, RecoveryTerminalHandoff, ResultRecord
from ..model import StoredUserInput, plain_text_input_content
from ..agent import AgentBindingContract
from ..task import TaskBindingContract
from ._archive_read import ContentReferenceReader
from ._archive import archive_scope_key, archive_content_scope, ArchiveContentInput, ContentArchive, ContentRecord, PreparedArchive
from ._payload import decode_payload_bytes
from ._message_root import NativeTextReference, NativeUserInputReference, NativeMessageRoot
from ..steps import native_store_key
from ._step_store import SqlStepStore
from ..model.messages import decode_model_messages, encode_model_messages
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from ._domain_codec import _encode_persisted_domain
from .codec import (
    decode_execution_terminal_details,
    binding_reference,
    decode_envelope,
    encode_envelope,
    pending_operation_reference,
    encode_execution_content,
    decode_execution_content,
    decode_execution_payload,
    execution_payload_reference,
    decode_domain,
    execution_payload_slots,
    payload_reference,
    native_user_input_reference,
    validate_native_user_input,
    restore_native_user_input,
    native_text_reference,
    validate_native_text_payload,
    map_execution_payload_slots,
)
from .state import GroupRecordReader, StateStorageGroup, StateStore, StateTransaction, StoredRecord, active_state_scope

from ._execution_policy_content import (POLICY_CODEC, policy_reference, policy_values, encode_policy, decode_policy, expand_policy, expand_policy_records)

BINDING_CODEC = "execution-binding"
PAYLOAD_CODEC = "execution-payload"


class _ContentReadRequired(AIError):
    """A declared Execution reference needs an unopened snapshot member."""

    def __init__(self, group: StateStorageGroup) -> None:
        super().__init__(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content_read", "reason": "referenced_archive_snapshot_member_not_open"},
        )
        self.group = group


def _payloads(record: StoredRecord) -> tuple[tuple[tuple[str, ...], Mapping], ...]:
    return execution_payload_slots(decode_envelope(record.data).value["payload"])


def _map_payloads(record: StoredRecord, mapper: Callable[[Mapping], JsonValue]) -> StoredRecord:
    envelope = decode_envelope(record.data)
    return replace(record, data=encode_envelope({**envelope.value,
        "payload": map_execution_payload_slots(envelope.value["payload"], mapper)}))


def _content(record: StoredRecord, contents: Mapping[tuple[str, str, str], ContentRecord]) -> Iterator[tuple[tuple[str, str, str], ContentRecord]]:
    if record.kind != "execution":
        return
    references = [(binding_reference(_binding(record)), BINDING_CODEC), (policy_reference(record), POLICY_CODEC)]
    references.extend((payload_reference(payload), PAYLOAD_CODEC) for _, payload in _payloads(record))
    for reference, codec in references:
        if reference is None:
            continue
        content = contents.get(reference)
        if (content is None or content.identity != reference[2] or content.codec != codec
                or content.payload is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "archive_content_identity_codec_or_layout_mismatch"},
            )
        yield reference, content


def _decode_payload(raw: bytes) -> StoredPayload | StoredUserInput | PendingToolContinuation | RecoveryTerminalHandoff | ResultRecord | Mapping:
    try:
        value = json.loads(raw)
        if not isinstance(value, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "decoded_payload_not_mapping"},
            )
        target = {"stored_user_input": StoredUserInput, "stored_payload": StoredPayload,
                  "pending_tool_continuation": PendingToolContinuation,
                  "recovery_terminal_handoff": RecoveryTerminalHandoff, "result_record": ResultRecord}.get(value.get("$dataclass"))
        if target is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "payload_codec_not_registered"},
            )
        return value if target in {PendingToolContinuation, RecoveryTerminalHandoff, ResultRecord} else decode_domain(value, target)
    except (UnicodeError, ValueError, TypeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "payload_decode_failed"},
        ) from error



def _binding(record: StoredRecord) -> object:
    try:
        payload = decode_envelope(record.data).value["payload"]
        if not isinstance(payload, Mapping) or payload.get("$dataclass") != "execution_record":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "execution_record_discriminator_invalid"},
            )
        fields = payload["fields"]
        if not isinstance(fields, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "execution_record_fields_not_mapping"},
            )
        binding = fields["binding"]
        if not isinstance(binding, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "execution_binding_not_mapping"},
            )
        return binding
    except (KeyError, TypeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "execution_binding_fields_missing"},
        ) from error


def _with_binding(record: StoredRecord, binding: JsonValue) -> StoredRecord:
    envelope = decode_envelope(record.data)
    payload = envelope.value["payload"]
    return replace(record, data=encode_envelope({**envelope.value, "payload": {
        **payload, "fields": {**payload["fields"], "binding": binding},
    }}))


def expand_binding(record: StoredRecord, raw: bytes) -> StoredRecord:
    """Restore typed binding fields from the selected content owner."""
    reference = binding_reference(_binding(record))
    if reference is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "execution_binding_reference_missing"},
        )
    try:
        binding = json.loads(raw)
    except (UnicodeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "external_binding_decode_failed"},
        ) from error
    if not isinstance(binding, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "external_binding_not_mapping"},
        )
    decode_domain(binding, AgentBindingContract | TaskBindingContract)
    return _with_binding(record, binding)


def snapshot_execution_content_size(record: StoredRecord, contents: Mapping[tuple[str, str, str], ContentRecord]) -> int:
    """Return decoded bytes retained for this execution, without hydrating them."""
    return sum(content.raw_size for _reference, content in _content(record, contents))


def expand_snapshot_execution_content(record: StoredRecord, contents: Mapping[tuple[str, str, str], ContentRecord],
                                     *, namespace: str, tenant_id: str,
                                     reserve: Callable[[int], None] | None = None,
                                     operations: Mapping = {}) -> StoredRecord:
    return _expand_execution_content(record, contents, content_scope=archive_content_scope(namespace, tenant_id),
                                     reserve=reserve, operations=operations)


def expand_retained_execution_content(record: StoredRecord, contents: Mapping[tuple[str, str, str], ContentRecord], *, operations: Mapping = {}) -> StoredRecord:
    """Resolve retained owners across all scopes in one offline physical store."""
    return _expand_execution_content(record, contents, content_scope=None, operations=operations)


def _expand_execution_content(record: StoredRecord, contents: Mapping[tuple[str, str, str], ContentRecord],
                              *, content_scope: str | None,
                              reserve: Callable[[int], None] | None = None, operations: Mapping = {}) -> StoredRecord:
    if record.kind != "execution":
        return record
    decoded = {}
    for reference, content in _content(record, contents):
        if content_scope is not None and reference[1] != content_scope:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "execution_content_scope_mismatch"},
            )
        if reserve is not None:
            reserve(content.raw_size)
        decoded[reference] = decode_payload_bytes(content.body, codec=content.compression,
            raw_digest=content.raw_digest, raw_size=content.raw_size)
    policy = policy_reference(record)
    if policy is not None:
        record = expand_policy(record, decoded[policy])
    binding = binding_reference(_binding(record))
    if binding is not None:
        record = expand_binding(record, decoded[binding])
    values = {reference: _decode_payload(raw) for reference, raw in decoded.items()
              if reference != binding and reference != policy}
    values.update(operations)
    def expand(payload: Mapping) -> JsonValue:
        reference = payload_reference(payload)
        return payload if reference is None else _encode_persisted_domain(decode_execution_payload(payload, values))
    return _map_payloads(record, expand)


def _project_native_text_payload(reference: NativeTextReference, message: ModelMessage) -> StoredPayload:
    if (not isinstance(message, ModelResponse)
            or not 0 <= reference.part_index < len(message.parts)):
        raise ValueError("native output source is not a response part")
    part = message.parts[reference.part_index]
    if reference.projection == "tool-call-output":
        if (not isinstance(part, ToolCallPart) or part.tool_name != reference.tool_name
                or part.tool_call_id != reference.tool_call_id):
            raise ValueError("native output tool identity mismatch")
        value = part.args_as_dict()
    else:
        if not isinstance(part, TextPart):
            raise ValueError("native output source is not text")
        value = part.content if reference.projection == "text" else {"text": part.content}
    return validate_native_text_payload(reference, StoredPayload.inline_json(value))


def restore_native_text_payload(reference: NativeTextReference, raw: bytes) -> StoredPayload:
    """Rebuild exact output semantics from an authenticated fixed response part."""
    try:
        messages = decode_model_messages(raw)
        if len(messages) != 1:
            raise ValueError("native output source is not a response part")
        return _project_native_text_payload(reference, messages[0])
    except (TypeError, ValueError, KeyError, IndexError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_content", "reason": "native_text_payload_restore_failed"},
        ) from error


def select_native_text_reference(
    output: StoredPayload, root: NativeMessageRoot, messages: Sequence[ModelMessage],
) -> NativeTextReference | None:
    """Find a unique exact final-response projection after the caller validates the archive owner."""
    response_index = next((index for index in range(len(messages) - 1, -1, -1)
                           if isinstance(messages[index], ModelResponse)), None)
    if response_index is None:
        return None
    message = messages[response_index]
    trailing = messages[response_index + 1:]
    root = root.slice(response_index, response_index + 1)
    raw = encode_model_messages((message,))
    try:
        canonical, = decode_model_messages(raw)
    except (AIError, TypeError, ValueError, KeyError, IndexError):
        return None
    expected = canonical_json_bytes(output.to_json())
    matches = []
    for index, part in enumerate(message.parts):
        if isinstance(part, TextPart):
            if trailing:
                continue
            projections = tuple(NativeTextReference(root, projection, index)
                                for projection in ("text", "assistant-text-output"))
        elif isinstance(part, ToolCallPart):
            # Output-tool completion may append its acknowledgement. Never
            # walk back across a retry, a new response or unrelated effects.
            if any(not isinstance(item, ModelRequest) or not item.parts
                   or any(not isinstance(reply, ToolReturnPart)
                          or reply.tool_call_id != part.tool_call_id or reply.tool_name != part.tool_name
                          for reply in item.parts) for item in trailing):
                continue
            projections = (NativeTextReference(root, "tool-call-output", index, part.tool_name, part.tool_call_id),)
        else:
            continue
        for reference in projections:
            try:
                value = _project_native_text_payload(reference, canonical)
            except (AIError, TypeError, ValueError, KeyError, IndexError):
                continue
            if canonical_json_bytes(value.to_json()) == expected:
                matches.append(reference)
    return matches[0] if len(matches) == 1 else None


def expand_native_execution_content(
    record: StoredRecord, payloads: Mapping[NativeTextReference | NativeUserInputReference, StoredPayload | StoredUserInput | PendingToolContinuation | RecoveryTerminalHandoff | ResultRecord | Mapping],
) -> StoredRecord:
    if record.kind != "execution":
        return record
    def expand(payload: Mapping) -> JsonValue:
        reference = native_user_input_reference(payload) or native_text_reference(payload)
        if reference is None:
            return payload
        restored = payloads.get(reference)
        return _encode_persisted_domain(validate_native_user_input(reference, restored) if isinstance(reference, NativeUserInputReference)
                                        else validate_native_text_payload(reference, restored))
    return _map_payloads(record, expand)


class ExecutionContent:
    def __init__(self, store: StateStore, *, namespace: str, tenant_id: str) -> None:
        self._store, self._namespace, self._tenant_id = store, namespace, tenant_id
        self._pending_source = store
        self._content_archive: ContentArchive | None = None
        self._archive_object_reader: Callable[[ObjectRef], Awaitable[bytes]] | None = None
        self._share_content = True
        # This cache saves immutable encoding work, never proves source existence.
        self._payload_encodings: dict[int, tuple[ref, ArchiveContentInput | tuple[str, bytes]]] = {}
        self._binding_encodings: dict[int, tuple[ref, ArchiveContentInput]] = {}
        self._projections: dict[int, tuple[ref, StoredRecord]] = {}

    def bind_archive_object_reader(self, reader: Callable[[ObjectRef], Awaitable[bytes]]) -> None:
        """Bind native attachment reads to this storage group's archive."""
        self._archive_object_reader = reader

    def bind_pending_operation_source(self, source: StateStore) -> None:
        if source.storage_group is not self._store.storage_group:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        self._pending_source = source

    def enable_sharing(self) -> None:
        """Allow immutable Execution content to be prepared at its next write boundary."""
        self._share_content = True

    async def initialize(self, *, create: bool, share_content: bool = True) -> None:
        if share_content:
            self.enable_sharing()
        if self._content_archive is not None:
            return
        group = self._store.storage_group
        if not isinstance(group, StateStorageGroup):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "execution_content", "reason": "execution_content_storage_group_missing"},
            )
        active = active_state_scope()
        if active is not None:
            opened = group.opened_archive
            if opened is None:
                return
            if active.group is not group or opened[1] not in active.transactions:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "archive_transaction_group_mismatch"},
                )
        else:
            opened = group.opened_archive or await group.open_archive(create=create)
        if opened is None:
            return
        scope, store = opened
        # Immutable Execution bodies stay in the database for atomic publication
        # and complete offline snapshot validation before state is admitted.
        self._content_archive = ContentArchive(store, scope, namespace=self._namespace,
                                               tenant_id=self._tenant_id, object_store=None,
                                               object_reader=self._archive_object_reader)

    async def _archive(self, *, create: bool = False) -> ContentArchive:
        active = active_state_scope()
        group = self._store.storage_group
        if not create and active is not None and not active.writable and active.group is group:
            opened = group.opened_archive
            if opened is None or opened[1] not in active.transactions:
                raise _ContentReadRequired(group)
        await self.initialize(create=create, share_content=False)
        if self._content_archive is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "content_archive_not_initialized"},
            )
        active = active_state_scope()
        if active is not None and (active.group is not self._store.storage_group
                                   or self._content_archive.store not in active.transactions):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "active_archive_transaction_mismatch"},
            )
        return self._content_archive

    async def prefetch_projection_owners(
        self, keys: Sequence[bytes], *, bindings: bool = False, result: bool = False,
        result_body: bool = False,
        input_body: bool = False, additional_records: Mapping | None = None,
        terminal_write_sources: bool = False,
    ) -> None:
        """Capture current control rows and only the immutable slots consumed next."""
        active = active_state_scope()
        if (not keys or active is None or active.group is not self._store.storage_group
                or self._store not in active.transactions
                or not isinstance(active.record_reader, ContentReferenceReader)
                or self._store.storage_group.opened_archive is None):
            return
        paths = [("runtime_policy", "$runtime_policy")]
        native_paths = []
        if input_body:
            paths.append(("stored_user_input", "fields", "content", "$execution_payload"))
            native_paths.append(("stored_user_input", "fields", "content", "$native_user_input"))
        if bindings:
            paths.append(("binding", "$execution_binding"))
        if result:
            paths.append(("result", "fields", "content", "$execution_payload"))
        if result_body:
            paths.append(("result", "fields", "output", "fields", "content", "$execution_payload"))
            native_paths.append(("result", "fields", "output", "fields", "content", "$native_text"))
        archive = await self._archive()
        from ._sql import SqlStateStorageGroup, SqlStateStore

        source_options = ({"terminal_write_sources": True}
                          if terminal_write_sources and active.writable
                          and type(active.group) is SqlStateStorageGroup
                          and type(self._store) is SqlStateStore else {})
        await active.record_reader.read_content_references(
            owner_store=self._store, owner_keys=keys, content_store=archive.store,
            content_scope_key=archive_scope_key(self._namespace, self._tenant_id),
            content_paths=tuple(("value", "payload", "fields", *path) for path in paths),
            native_root_paths=tuple(("value", "payload", "fields", *path) for path in native_paths),
            additional_records=additional_records,
            fixed_projection=True, **source_options,
        )

    async def prefetch_configuration_owner(self, hint: StoredRecord) -> None:
        """Use earlier reference addresses only to batch a fresh owner observation."""
        active = active_state_scope()
        if (active is None or active.writable or active.group is not self._store.storage_group
                or self._store not in active.transactions
                or not isinstance(active.record_reader, GroupRecordReader)):
            return
        try:
            references = tuple(reference for reference in (binding_reference(_binding(hint)), policy_reference(hint))
                               if reference is not None)
        except AIError:
            return
        if not references:
            return
        archive = await self._archive()
        if any(reference[:2] != (archive.scope_id, archive.content_scope) for reference in references):
            return
        # These are hints, not retained values or source-existence evidence. The
        # current owner and hinted content are both read in the active snapshot;
        # normal decoding follows the current owner's refs, including changes.
        await active.record_reader.get_records({
            self._store: (hint.key,),
            archive.store: archive.content_identity_keys(tuple(reference[2] for reference in references)),
        })

    async def expand(self, record: StoredRecord) -> StoredRecord:
        return (await self.expand_many((record,)))[0]

    async def expand_policies(self, records: Sequence[StoredRecord], *,
                              reserve: Callable[[int], None] | None = None) -> tuple[StoredRecord, ...]:
        return await self._expand_configuration(records, bindings=False, policies=True, reserve=reserve)

    async def expand_bindings(self, records: Sequence[StoredRecord]) -> tuple[StoredRecord, ...]:
        return await self._expand_configuration(records, bindings=True, policies=True)

    async def _expand_configuration(self, records: Sequence[StoredRecord], *, bindings: bool = True,
                                    policies: bool = False,
                                    reserve: Callable[[int], None] | None = None) -> tuple[StoredRecord, ...]:
        binding_refs = tuple(binding_reference(_binding(record)) if bindings else None for record in records)
        policy_refs = tuple(policy_reference(record) if policies else None for record in records)
        references = (*binding_refs, *policy_refs)
        if not any(reference is not None for reference in references):
            return tuple(records)
        archive = await self._archive()
        if any(reference is not None and reference[:2] != (archive.scope_id, archive.content_scope)
               for reference in references):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "configuration_reference_scope_mismatch"},
            )
        counts = Counter(reference[2] for reference in references if reference is not None)
        identities = tuple(counts)
        codecs = {reference[2]: codec for refs, codec in ((binding_refs, BINDING_CODEC), (policy_refs, POLICY_CODEC))
                  for reference in refs if reference is not None}
        # Both configuration families belong to the same owner snapshot. Capture
        # their metadata together, rather than querying each family and then
        # querying binding metadata again just to load its inline bytes.
        captured, load = await archive.capture_content_records(identities)
        records_by_id = dict(zip(identities, captured, strict=True))
        for identity, content in records_by_id.items():
            if content.codec != codecs[identity] or content.payload is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "configuration_codec_or_payload_mismatch"},
                )
            if reserve is not None:
                reserve(counts[identity] * content.raw_size)
        contents = dict(zip(identities, await load(identities), strict=True))
        if policies:
            records = expand_policy_records(records, {reference: contents[reference[2]]
                for reference in policy_refs if reference is not None})
        decoded_bindings = {}
        expanded = []
        for record, binding in zip(records, binding_refs, strict=True):
            if binding is not None:
                if binding not in decoded_bindings:
                    decoded_bindings[binding] = _binding(expand_binding(record, contents[binding[2]]))
                record = _with_binding(record, decoded_bindings[binding])
            expanded.append(record)
        return tuple(expanded)


    def remember_projection(self, value: ExecutionRecord, record: StoredRecord) -> None:
        key = id(value)
        existing = self._projections.get(key)
        if existing is None or existing[0]() is not value:
            # A later uncommitted representation must not replace this value's
            # original source projection. New control values get their own entry.
            self._projections[key] = (ref(value, lambda _value: self._projections.pop(key, None)), record)

    def projection(self, value: ExecutionRecord) -> StoredRecord | None:
        cached = self._projections.get(id(value))
        return cached[1] if cached is not None and cached[0]() is value else None

    @staticmethod
    def payload_values(value: ExecutionRecord) -> tuple[StoredPayload | StoredUserInput | PendingToolContinuation | RecoveryTerminalHandoff | ResultRecord | Mapping, ...]:
        values = [value.stored_user_input]
        if value.result is not None and value.result.output is not None:
            values.append(value.result.output)
        recovery = value.recovery
        handoff = None if recovery is None else recovery.terminal_handoff
        if recovery is not None and recovery.pending_tools is not None:
            values.extend(call.arguments_payload for call in (*recovery.pending_tools.approvals, *recovery.pending_tools.calls))
            values.append(recovery.pending_tools)
        if handoff is not None and handoff.outcome.output is not None:
            values.append(handoff.outcome.output)
        if value.result is not None:
            values.append(value.result)
        if handoff is not None:
            values.append(handoff)
        return tuple(values)

    def _encoding(self, payload: StoredPayload | StoredUserInput | PendingToolContinuation | RecoveryTerminalHandoff | ResultRecord | Mapping) -> ArchiveContentInput | tuple[str, bytes]:
        key = id(payload)
        cached = self._payload_encodings.get(key)
        if cached is not None and cached[0]() is payload:
            return cached[1]
        from .codec import encode_domain
        wire = (_encode_persisted_domain(payload) if isinstance(payload, (PendingToolContinuation, ResultRecord, RecoveryTerminalHandoff))
                else encode_domain(payload))
        if isinstance(payload, ResultRecord):
            wire = {**wire, "fields": {**wire["fields"], "output": None}}
        elif isinstance(payload, PendingToolContinuation):
            fields_value = dict(wire["fields"])
            for name in ("approvals", "calls"):
                fields_value[name] = {"$tuple": [{**call, "fields": {**call["fields"], "arguments_payload": None}}
                    for call in fields_value[name]["$tuple"]]}
            wire = {**wire, "fields": fields_value}
        elif isinstance(payload, RecoveryTerminalHandoff):
            outcome = wire["fields"]["outcome"]
            outcome_fields = {name: item for name, item in outcome["fields"].items()
                              if name not in {"safe_error_details", "error_diagnostics"}}
            outcome = {**outcome, "fields": {**outcome_fields, "output": None}}
            wire = {**wire, "fields": {**wire["fields"], "outcome": outcome}}
        content = ArchiveContentInput(PAYLOAD_CODEC, canonical_json_bytes(wire))
        try:
            weak = ref(payload, lambda _value: self._payload_encodings.pop(key, None))
        except TypeError:
            # Slotted result/control values need not expose a weakref slot.
            # Encoding caches are optional and must not retain their owners.
            return content
        self._payload_encodings[key] = (weak, content)
        return content

    def _binding_encoding(self, binding: AgentBindingContract | TaskBindingContract) -> ArchiveContentInput:
        key = id(binding)
        cached = self._binding_encodings.get(key)
        if cached is not None and cached[0]() is binding:
            return cached[1]
        content = ArchiveContentInput(BINDING_CODEC, canonical_json_bytes(_encode_persisted_domain(binding)))
        self._binding_encodings[key] = (ref(binding, lambda _value: self._binding_encodings.pop(key, None)), content)
        return content

    async def pending_operations(self, records: Sequence[StoredRecord]) -> dict:
        from ._pending_operation_reference import read_pending_operations
        references = {identity: record for record in records for _, payload in _payloads(record)
                      if (identity := pending_operation_reference(payload)) is not None}
        if not references:
            return {}
        from ._tool_operation_content import ToolContentReadRequired
        try:
            values = await read_pending_operations(self._pending_source, tuple(references), namespace=self._namespace, tenant_id=self._tenant_id)
        except ToolContentReadRequired as error:
            raise _ContentReadRequired(self._store.storage_group) from error
        result = {}
        for value in values:
            fields = decode_envelope(references[value.tool_operation_id].data).value["payload"]["fields"]
            if value.execution_id != fields["execution_id"] or value.arguments_payload is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "pending_tool_arguments_or_identity_mismatch"},
                )
            result[("pending-operation", value.tool_operation_id)] = value
        if len(result) != len(references):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "pending_tool_result_count_mismatch"},
            )
        for record in records:
            execution_id = decode_envelope(record.data).value["payload"]["fields"]["execution_id"]
            for _, payload in _payloads(record):
                identity = pending_operation_reference(payload)
                if identity is not None and result[("pending-operation", identity)].execution_id != execution_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_content", "reason": "pending_tool_execution_identity_mismatch"},
                    )
        return result

    async def admitted_pending_operations(self, value: ExecutionRecord) -> dict:
        from ._pending_operation_reference import read_pending_operations
        pending = None if value.recovery is None else value.recovery.pending_tools
        active = active_state_scope()
        if (pending is None or active is None or not active.writable or self._store not in active.transactions
                or self._pending_source not in active.transactions):
            return {}
        from .state import StateContentDependencies
        if self._pending_source is not self._store and not isinstance(self._store, StateContentDependencies):
            return {}
        calls = (*pending.approvals, *pending.calls)
        sources = {source.tool_operation_id: source for source in
                   await read_pending_operations(self._pending_source, tuple(call.operation_id for call in calls),
                                                 namespace=self._namespace, tenant_id=self._tenant_id)}
        result = {}
        occurrences = Counter(id(call.arguments_payload) for call in calls)
        other_payloads = {id(value.stored_user_input.payload)}
        if value.result is not None and value.result.output is not None:
            other_payloads.add(id(value.result.output))
        if value.recovery.terminal_handoff is not None and value.recovery.terminal_handoff.outcome.output is not None:
            other_payloads.add(id(value.recovery.terminal_handoff.outcome.output))
        for call in calls:
            # Object identity indexes encoder substitutions, not operation
            # identity. Shared Python payload objects cannot select two owners.
            if occurrences[id(call.arguments_payload)] != 1 or id(call.arguments_payload) in other_payloads:
                continue
            source = sources.get(call.operation_id)
            if (source is not None and source.execution_id == value.execution_id
                    and source.tool_call_id == call.tool_call_id and source.tool_name == call.tool_name
                    and canonical_json_bytes(_encode_persisted_domain(source.capability_ref))
                    == canonical_json_bytes(_encode_persisted_domain(call.capability_ref))
                    and canonical_json_bytes(_encode_persisted_domain(source.arguments_payload))
                    == canonical_json_bytes(_encode_persisted_domain(call.arguments_payload))):
                result[id(call.arguments_payload)] = call.operation_id
        return result

    async def prepare_value(self, value: ExecutionRecord) -> None:
        if self._share_content:
            await self.initialize(create=True)

    async def prepare_terminal_content(
        self, value: ExecutionRecord, prepared: PreparedArchive, *, result_source: NativeTextReference | None = None,
    ) -> None:
        """Add newly terminal bytes to the caller's matching publication bundle."""
        if value.result is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "terminal_content_result_missing"},
            )
        selected = [value.result]
        if result_source is None and value.result.output is not None:
            selected.append(value.result.output)
        if value.safe_error_details or value.error_diagnostics is not None:
            selected.append(StoredPayload.inline_json({
                "safe_error_details": _encode_persisted_domain(value.safe_error_details),
                "error_diagnostics": _encode_persisted_domain(value.error_diagnostics),
            }))
        archive = await self._archive(create=True)
        encoded = tuple(self._encoding(payload) for payload in selected)
        await archive.prepare_content(tuple(
            item if isinstance(item, ArchiveContentInput) else (PAYLOAD_CODEC, item[1]) for item in encoded
        ), prepared)

    async def encode(self, value: ExecutionRecord, *, previous: StoredRecord | None = None,
                     result_source: NativeTextReference | None = None,
                     _admitted_input_source: NativeUserInputReference | None = None,
                     observed_value: ExecutionRecord | None = None,
                     verified_native_previous: ExecutionRecord | None = None) -> JsonValue:
        """Publish new immutable bodies with the same transaction as their owner."""
        if observed_value is not None and (previous is None or self.projection(observed_value) is not previous):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "observed_execution_projection_mismatch"},
            )
        output = None if value.result is None else value.result.output
        # Native locations own the value, not a redundant digest in records.
        # Reuse requires comparing the current canonical source, never trusting
        # a proposed in-memory value merely because its type still matches.
        if verified_native_previous is not None:
            # Only the terminal writer supplies this proof: it decoded this
            # exact projection in its current transaction, and has performed
            # no source writes since. Other paths must authenticate anew.
            active = active_state_scope()
            if (previous is None or self.projection(verified_native_previous) is not previous
                    or active is None or not active.writable
                    or self._store not in active.transactions):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "prior_native_projection_or_transaction_mismatch"},
                )
            previous_native = {}
            for path, payload in _payloads(previous):
                reference = native_user_input_reference(payload) or native_text_reference(payload)
                if reference is None:
                    continue
                if path == ("stored_user_input",):
                    previous_native[reference] = verified_native_previous.stored_user_input
                elif path == ("result", "fields", "output") and verified_native_previous.result is not None:
                    previous_native[reference] = verified_native_previous.result.output
                elif (path == ("recovery", "fields", "terminal_handoff", "fields", "output")
                      and verified_native_previous.recovery is not None
                      and verified_native_previous.recovery.terminal_handoff is not None):
                    previous_native[reference] = verified_native_previous.recovery.terminal_handoff.outcome.output
                else:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_content", "reason": "terminal_handoff_output_already_present"},
                    )
        else:
            previous_native = (await self.read_payloads((previous,), native_only=True) if previous is not None and any(
                native_user_input_reference(payload) is not None or native_text_reference(payload) is not None
                for _, payload in _payloads(previous)) else {})
        if result_source is None and previous is not None and output is not None:
            for path, payload in _payloads(previous):
                if path == ("result", "fields", "output"):
                    previous_source = native_text_reference(payload)
                    if (previous_source is not None and previous_native.get(previous_source) is not None
                            and canonical_json_bytes(previous_native[previous_source].to_json()) == canonical_json_bytes(output.to_json())):
                        result_source = previous_source
        if result_source is not None:
            opened = self._store.storage_group.opened_archive
            if (output is None or output.kind != "inline" or output.encoding != "json"
                    or opened is None or result_source.root.group_id != opened[0]
                    or result_source.root.store_key != native_store_key(self._namespace, self._tenant_id)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "native_output_payload_or_source_mismatch"},
                )
        input_source = _admitted_input_source
        if input_source is not None:
            opened = self._store.storage_group.opened_archive
            if (previous is not None or opened is None or input_source.root.group_id != opened[0]
                    or input_source.root.store_key != native_store_key(self._namespace, self._tenant_id)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            validate_native_user_input(input_source, value.stored_user_input)
        if previous is not None:
            for path, payload in _payloads(previous):
                if path == ("stored_user_input",):
                    source = native_user_input_reference(payload)
                    if source is not None:
                        validate_native_user_input(source, value.stored_user_input)
                        if previous_native.get(source) != value.stored_user_input:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "execution_content", "reason": "prior_native_input_mismatch"},
                            )
                        input_source = source
        terminal_details = (None if not value.safe_error_details and value.error_diagnostics is None else
            StoredPayload.inline_json({
                "safe_error_details": _encode_persisted_domain(value.safe_error_details),
                "error_diagnostics": _encode_persisted_domain(value.error_diagnostics),
            }))
        handoff = None if value.recovery is None else value.recovery.terminal_handoff
        handoff_details = (None if handoff is None or not handoff.outcome.safe_error_details
            and handoff.outcome.error_diagnostics is None else StoredPayload.inline_json({
                "safe_error_details": _encode_persisted_domain(handoff.outcome.safe_error_details),
                "error_diagnostics": _encode_persisted_domain(handoff.outcome.error_diagnostics),
            }))
        details_values = tuple(item for item in (terminal_details, handoff_details) if item is not None)
        admitted = await self.admitted_pending_operations(value)
        selected = [(payload, self._encoding(payload)) for payload in (*details_values, *self.payload_values(value))
                    if (result_source is None or payload is not output)
                    and (input_source is None or payload is not value.stored_user_input)]
        selected = [(payload, encoded) for payload, encoded in selected if encoded is not None and id(payload) not in admitted]
        if admitted:
            compact = []
            for payload, encoded in selected:
                if isinstance(payload, PendingToolContinuation):
                    wire = json.loads(encoded.raw if isinstance(encoded, ArchiveContentInput) else encoded[1])
                    for name in ("approvals", "calls"):
                        for call, entry in zip(getattr(payload, name), wire["fields"][name]["$tuple"], strict=True):
                            if id(call.arguments_payload) in admitted:
                                entry["fields"] = {key: entry["fields"][key] for key in ("operation_id", "metadata")}
                    encoded = ArchiveContentInput(PAYLOAD_CODEC, canonical_json_bytes(wire))
                compact.append((payload, encoded))
            selected = compact
        binding = self._binding_encoding(value.binding)
        active = active_state_scope()
        opened = self._store.storage_group.opened_archive
        if active is not None and (opened is None or opened[1] not in active.transactions):
            # An accepted execution must never fall back to a second inline owner.
            # Callers entering their own transaction must prepare content first.
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "execution_content", "reason": "execution_content_archive_not_enlisted"},
            )
        archive = await self._archive(create=True)
        retained = {reference for _, payload in _payloads(previous)
                    if (reference := payload_reference(payload)) is not None} if previous is not None else set()
        if any(reference[:2] != (archive.scope_id, archive.content_scope) for reference in retained):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "retained_content_scope_mismatch"},
            )
        previous_binding = None if previous is None else binding_reference(_binding(previous))
        if previous_binding is not None and previous_binding[:2] != (archive.scope_id, archive.content_scope):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "prior_binding_scope_mismatch"},
            )
        encoded_payloads = {} if result_source is None else {id(output): {
            "$dataclass": "stored_payload", "schema": 1, "fields": {"content": result_source.to_json()}}}
        if input_source is not None:
            encoded_payloads[id(value.stored_user_input)] = {"$dataclass": "stored_user_input", "schema": 1,
                                                           "fields": {"content": input_source.to_json()}}
        encoded_payloads.update({key: {"$dataclass": "stored_payload", "schema": 1,
            "fields": {"content": {"$pending_operation": identity, "source": "checkpoint"}}} for key, identity in admitted.items()})
        missing = []
        for payload, content in selected:
            identity = content.identity if isinstance(content, ArchiveContentInput) else content[0]
            reference = archive.scope_id, archive.content_scope, identity
            if reference not in retained:
                missing.append(content if isinstance(content, ArchiveContentInput) else (PAYLOAD_CODEC, content[1]))
            wire = {StoredUserInput: "stored_user_input", StoredPayload: "stored_payload",
                    PendingToolContinuation: "pending_tool_continuation", RecoveryTerminalHandoff: "recovery_terminal_handoff", ResultRecord: "result_record"}[type(payload)]
            encoded_payloads[id(payload)] = {"$dataclass": wire, "schema": 1,
                "fields": {"content": {"$execution_payload": identity,
                    "archive_scope": archive.scope_id, "content_scope": archive.content_scope}}}
            if isinstance(payload, PendingToolContinuation):
                encoded_payloads[id(payload)]["fields"]["arguments"] = {
                    str(index): encoded_payloads[id(call.arguments_payload)]
                    for index, call in enumerate((*payload.approvals, *payload.calls))}
            if isinstance(payload, RecoveryTerminalHandoff):
                encoded_payloads[id(payload)]["fields"]["terminal_details"] = (
                    None if handoff_details is None else encoded_payloads[id(handoff_details)])
            if isinstance(payload, (ResultRecord, RecoveryTerminalHandoff)):
                body = payload.output if isinstance(payload, ResultRecord) else payload.outcome.output
                encoded_payloads[id(payload)]["fields"]["output"] = None if body is None else encoded_payloads[id(body)]
        binding_identity = binding.identity
        if previous_binding != (archive.scope_id, archive.content_scope, binding_identity):
            missing.append(binding)
        previous_policy = None if previous is None else policy_reference(previous)
        effective_policy = policy_values(value)
        if previous_policy is None:
            policy = encode_policy(effective_policy)
            policy_identity = policy.identity
            missing.append(policy)
            policy_overrides = {}
        else:
            if previous_policy[:2] != (archive.scope_id, archive.content_scope):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "prior_policy_scope_mismatch"},
                )
            policy_identity = previous_policy[2]
            if (observed_value is not None
                    and canonical_json_bytes(effective_policy) == canonical_json_bytes(policy_values(observed_value))):
                # A confirmed observed boundary retains its unchanged fixed policy.
                # The caller still CASes that owner's physical revision; ordinary
                # reads and policy changes must inspect their current source.
                policy_overrides = decode_envelope(previous.data).value["payload"]["fields"].get("runtime_overrides", {})
            elif encode_policy(effective_policy).identity == policy_identity:
                # The exact admitted base needs no delta. Retain its immutable
                # identity without reading configuration for a control-only CAS.
                policy_overrides = {}
            else:
                policy_raw, = await archive.read_contents((previous_policy[2],), codec=POLICY_CODEC)
                base_policy = decode_policy(policy_raw)
                policy_overrides = {name: item for name, item in effective_policy.items()
                                    if canonical_json_bytes(item) != canonical_json_bytes(base_policy[name])}
        encoded_policy = {"$runtime_policy": policy_identity, "archive_scope": archive.scope_id,
                          "content_scope": archive.content_scope}
        encoded_binding = {"$execution_binding": binding_identity, "archive_scope": archive.scope_id,
                           "content_scope": archive.content_scope}
        if missing:
            await archive.ensure_content(tuple(missing))
        return encode_execution_content(value, encoded_payloads, binding=encoded_binding,
                                        policy=encoded_policy, policy_overrides=policy_overrides,
                                        terminal_details=None if terminal_details is None else encoded_payloads[id(terminal_details)])

    @staticmethod
    def has_native_input_candidate(prepared: PreparedArchive) -> bool:
        """Inspect new published bodies for an exact input source at any size."""
        for sequence in prepared.native_messages.values():
            for _identity, content in sequence.messages:
                if content.payload is not None:
                    continue
                raw = decode_payload_bytes(content.body, codec=content.compression,
                                           raw_digest=content.raw_digest, raw_size=content.raw_size)
                for message in decode_model_messages(raw):
                    if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart)
                            and (isinstance(part.content, str) or isinstance(part.content, (list, tuple))
                                 and bool(part.content) and all(isinstance(item, str) for item in part.content))
                            for part in message.parts):
                        return True
        return False

    async def project_user_input(
        self, record: StoredRecord, roots: Sequence[NativeMessageRoot], *, source_archive: ContentArchive,
    ) -> StoredRecord | None:
        """Authenticate published source bytes before replacing an accepted input."""
        wrapper = next(payload for path, payload in _payloads(record) if path == ("stored_user_input",))
        if native_user_input_reference(wrapper) is not None:
            return None
        reference = payload_reference(wrapper)
        # Additive wrapper metadata remains legal to read, but must not be lost
        # when choosing a different storage representation.
        if set(wrapper) != {"$dataclass", "schema", "fields"}:
            return None
        archive = await self._archive()
        if reference is None:
            original = decode_domain(wrapper, StoredUserInput)
            if wrapper != _encode_persisted_domain(original):
                return None
        else:
            if reference[:2] != (archive.scope_id, archive.content_scope):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "projected_user_input_scope_mismatch"},
                )
            raw, = await archive.read_contents((reference[2],), codec=PAYLOAD_CODEC)
            original = _decode_payload(raw)
            from .codec import encode_domain
            if raw != canonical_json_bytes(encode_domain(original)):
                return None
        prompt = plain_text_input_content(original) if isinstance(original, StoredUserInput) else None
        if prompt is None:
            return None
        if any(root.group_id != archive.scope_id or root.store_key != native_store_key(self._namespace, self._tenant_id)
               for root in roots):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "projected_user_input_native_owner_mismatch"},
            )
        native = SqlStepStore.for_state_store(self._store, namespace=self._namespace, tenant_id=self._tenant_id)
        active = active_state_scope()
        transaction = None if active is None or not active.writable else active.transactions.get(self._store)
        if native is None or transaction is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "projected_user_input_native_reader_missing"},
            )
        if (source_archive.store.storage_group is not self._store.storage_group
                or source_archive.scope_id != archive.scope_id
                or source_archive.content_scope != archive.content_scope):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        native.bind_message_archive(source_archive)
        batches = await (await native.capture_message_roots(roots, transaction=transaction))()
        for root, messages in zip(roots, batches, strict=True):
            for message_index, raw in enumerate(messages):
                decoded = decode_model_messages(raw)
                if len(decoded) != 1 or not isinstance(decoded[0], ModelRequest):
                    continue
                for part_index, part in enumerate(decoded[0].parts):
                    if not isinstance(part, UserPromptPart) or part.content != prompt:
                        continue
                    source = NativeUserInputReference(root.slice(message_index, message_index + 1), part_index)
                    if (canonical_json_bytes(_encode_persisted_domain(restore_native_user_input(source, raw)))
                            != canonical_json_bytes(_encode_persisted_domain(original))):
                        continue
                    replacement = {"$dataclass": "stored_user_input", "schema": 1,
                                   "fields": {"content": source.to_json()}}
                    envelope = decode_envelope(record.data)
                    payload = envelope.value["payload"]
                    return replace(record, storage_revision=record.storage_revision + 1, data=encode_envelope({
                        **envelope.value, "payload": {**payload, "fields": {**payload["fields"], "stored_user_input": replacement}}}))
        return None

    async def verify_result_source(self, source: NativeTextReference, output: StoredPayload | None) -> None:
        """Authenticate stored source bytes inside the owner's write transaction."""
        validate_native_text_payload(source, output)
        archive = await self._archive()
        if (source.root.group_id != archive.scope_id
                or source.root.store_key != native_store_key(self._namespace, self._tenant_id)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "result_source_owner_mismatch"},
            )
        active = active_state_scope()
        native = SqlStepStore.for_state_store(self._store, namespace=self._namespace, tenant_id=self._tenant_id)
        transaction = None if active is None or not active.writable else active.transactions.get(self._store)
        if native is None or transaction is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "result_source_native_reader_missing"},
            )
        native.bind_message_archive(archive)
        messages, = await (await native.capture_message_roots((source.root,), transaction=transaction))()
        if (len(messages) != 1 or canonical_json_bytes(restore_native_text_payload(source, messages[0]).to_json())
                != canonical_json_bytes(output.to_json())):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "result_source_message_or_payload_mismatch"},
            )

    async def read_payloads(self, records: Sequence[StoredRecord], *,
                            reserve: Callable[[int], None] | None = None,
                            projection: Literal["input", "result"] | None = None, native_only: bool = False,
                            reserve_native: Callable[[int], None] | None = None) -> dict[tuple[str, str, str] | NativeTextReference | NativeUserInputReference, StoredPayload | StoredUserInput | PendingToolContinuation | RecoveryTerminalHandoff | ResultRecord | Mapping]:
        projection_paths = (("stored_user_input",),) if projection == "input" else (("result",), ("result", "fields", "output"))
        slots = [payload for record in records for path, payload in _payloads(record)
                 if projection is None or path in projection_paths]
        native_references = [
            reference for payload in slots
            if (reference := native_user_input_reference(payload) or native_text_reference(payload)) is not None
        ]
        native_values = {}
        if native_references:
            archive = await self._archive()
            references_unique = tuple(dict.fromkeys(native_references))
            if any(source.root.group_id != archive.scope_id or source.root.store_key != native_store_key(
                    self._namespace, self._tenant_id) for source in references_unique):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "payload_source_owner_mismatch"},
                )
            native = SqlStepStore.for_state_store(self._store, namespace=self._namespace, tenant_id=self._tenant_id)
            active = active_state_scope()
            transaction = None if active is None else active.transactions.get(self._store)
            if native is None or transaction is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "native_payload_reader_missing"},
                )
            native.bind_message_archive(archive)
            batches = await (await native.capture_message_roots(
                tuple(source.root for source in references_unique), transaction=transaction, reserve=reserve_native or reserve))()
            for source, raw_messages in zip(references_unique, batches, strict=True):
                if len(raw_messages) != 1:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_content", "reason": "native_payload_message_count_invalid"},
                    )
                payload = (restore_native_user_input(source, raw_messages[0]) if isinstance(source, NativeUserInputReference)
                           else restore_native_text_payload(source, raw_messages[0]))
                native_values[source] = payload
        if native_only:
            # The writer compares only fixed Native values. Unrelated immutable
            # templates and pending tool arguments are not consumed here.
            return native_values
        references = [reference for payload in slots if (reference := payload_reference(payload)) is not None]
        if projection is None:
            native_values.update(await self.pending_operations(records))
        if not references:
            return native_values
        archive = await self._archive()
        if any(reference[:2] != (archive.scope_id, archive.content_scope) for reference in references):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_content", "reason": "payload_archive_scope_mismatch"},
            )
        counts = Counter(reference[2] for reference in references)
        identities = tuple(counts)
        def reserve_content(identity: str, size: int) -> None:
            if reserve is not None:
                reserve(counts[identity] * size)
        raws = await archive.read_contents(identities, codec=PAYLOAD_CODEC,
            reserve=reserve_content if reserve is not None else None)
        values = dict(native_values)
        for identity, raw in zip(identities, raws, strict=True):
            value = _decode_payload(raw)
            if not isinstance(value, Mapping):
                key = id(value)
                self._payload_encodings[key] = (ref(value, lambda _value, key=key: self._payload_encodings.pop(key, None)), (identity, raw))
            values[(archive.scope_id, archive.content_scope, identity)] = value
        return values

    async def terminal_matches(self, current: StoredRecord, candidate: StoredRecord, value: ExecutionRecord) -> bool:
        # Recovery templates may disappear or change phase when a prepared
        # handoff is published. Their identities are not terminal facts. When
        # terminal references change, read existing owners rather than using
        # candidate values as proof of the previous semantic projection.
        previous_fields = decode_envelope(current.data).value["payload"]["fields"]
        candidate_fields = decode_envelope(candidate.data).value["payload"]["fields"]
        if previous_fields.get("recorded_data") != candidate_fields.get("recorded_data"):
            return False
        terminal_fields = (
            "execution_id", "session_id", "parent_execution_id", "principal_id", "principal_kind",
            "status", "stored_user_input", "result", "created_at", "completed_at", "error_code",
            "safe_error_details", "error_diagnostics", "terminal_details", "conversation",
            "runtime_policy", "runtime_overrides",
        )
        if (previous_fields.get("completed_at") is not None
                and canonical_json_bytes({name: previous_fields[name] for name in terminal_fields if name in previous_fields})
                == canonical_json_bytes({name: candidate_fields[name] for name in terminal_fields if name in candidate_fields})):
            # An unchanged terminal representation retains the same immutable
            # content or Native slice owners. Control-only changes neither
            # consume nor republish bodies; readers still validate their sources.
            return True
        current, = await self.expand_policies((current,))
        payloads = await self.read_payloads((current,))
        previous = decode_execution_content(current.data, payloads, timeline=True)
        return previous.completed_at is None or previous.terminal_matches(value)

    async def expand_projection_components(
        self, records: Sequence[StoredRecord], *, result: bool = False,
        recovery: bool = False, terminal_details: bool = False,
    ) -> tuple[StoredRecord, ...]:
        """Read requested control templates only, retaining input/output locations."""
        paths = set()
        if result:
            paths.add(("result",))
        if recovery:
            paths.update({("recovery", "fields", "pending_tools"),
                          ("recovery", "fields", "terminal_handoff"),
                          ("recovery", "fields", "terminal_handoff", "fields", "terminal_details")})
        if terminal_details:
            paths.add(("terminal_details",))
        references = {reference for record in records for path, payload in _payloads(record)
                      if path in paths and (reference := payload_reference(payload)) is not None}
        decoded = {}
        if references:
            archive = await self._archive()
            if any(reference[:2] != (archive.scope_id, archive.content_scope) for reference in references):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_content", "reason": "projection_component_scope_mismatch"},
                )
            ordered = tuple(references)
            raws = await archive.read_contents(tuple(reference[2] for reference in ordered), codec=PAYLOAD_CODEC)
            decoded = {reference: _decode_payload(raw) for reference, raw in zip(ordered, raws, strict=True)}
        operations = await self.pending_operations(records) if recovery else {}
        values = []
        for record in records:
            envelope = decode_envelope(record.data)
            payload = envelope.value["payload"]
            fields_value = dict(payload["fields"])
            if terminal_details and "terminal_details" in fields_value and fields_value["terminal_details"] is None:
                if "safe_error_details" in fields_value or "error_diagnostics" in fields_value:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_content", "reason": "projected_error_fields_already_present"},
                    )
                fields_value.pop("terminal_details")
                fields_value.update(decode_execution_terminal_details(None))
            for path, wrapper in _payloads(record):
                if path == ("recovery", "fields", "terminal_handoff", "fields", "terminal_details"):
                    continue
                if path not in paths or (reference := payload_reference(wrapper)) is None:
                    continue
                value = decoded[reference]
                if path == ("terminal_details",):
                    details = decode_execution_terminal_details(value)
                    if "safe_error_details" in fields_value or "error_diagnostics" in fields_value:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "execution_content", "reason": "archived_error_fields_already_present"},
                        )
                    fields_value.pop("terminal_details")
                    fields_value.update(details)
                    continue
                expanded = dict(value) if isinstance(value, Mapping) else _encode_persisted_domain(value)
                if wrapper["$dataclass"] == "pending_tool_continuation":
                    from .codec import _restore_pending_arguments
                    expanded = _restore_pending_arguments(expanded, wrapper["fields"]["arguments"], operations)
                if wrapper["$dataclass"] in {"result_record", "recovery_terminal_handoff"}:
                    expanded_fields = dict(expanded["fields"])
                    if wrapper["$dataclass"] == "result_record":
                        expanded_fields["output"] = wrapper["fields"]["output"]
                    else:
                        outcome = expanded_fields["outcome"]
                        details_wrapper = wrapper["fields"]["terminal_details"]
                        details_reference = None if details_wrapper is None else payload_reference(details_wrapper)
                        if details_wrapper is not None and details_reference is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "execution_content", "reason": "error_details_reference_invalid"},
                            )
                        details = decode_execution_terminal_details(
                            None if details_reference is None else decoded[details_reference])
                        expanded_fields["outcome"] = {**outcome, "fields": {**outcome["fields"], **details,
                            "output": wrapper["fields"]["output"]}}
                    expanded["fields"] = expanded_fields
                current = fields_value
                for name in path[:-1]:
                    current[name] = dict(current[name])
                    current = current[name]
                current[path[-1]] = expanded
            values.append(replace(record, data=encode_envelope({**envelope.value,
                "payload": {**payload, "fields": fields_value}})))
        return tuple(values)

    async def expand_terminal_details(self, records: Sequence[StoredRecord]) -> tuple[StoredRecord, ...]:
        return await self.expand_projection_components(records, terminal_details=True)

    async def decode(self, record: StoredRecord, *, timeline: bool = False) -> ExecutionRecord | ExecutionTimelineRecord:
        return (await self.decode_many((record,), timeline=timeline))[0]

    async def decode_many(self, records: Sequence[StoredRecord], *,
                          timeline: bool = False) -> tuple[ExecutionRecord | ExecutionTimelineRecord, ...]:
        payloads = await self.read_payloads(records)
        expanded = await self.expand_policies(records) if timeline else await self.expand_bindings(records)
        values = []
        for original, record in zip(records, expanded, strict=True):
            value = decode_execution_content(record.data, payloads, timeline=timeline)
            if not timeline:
                self.remember_projection(value, original)
            values.append(value)
        return tuple(values)

    async def expand_many(self, records: Sequence[StoredRecord], *,
                          reserve: Callable[[int], None] | None = None,
                          reserve_native: Callable[[int], None] | None = None) -> tuple[StoredRecord, ...]:
        payloads = await self.read_payloads(records, reserve=reserve, reserve_native=reserve_native)
        records = await self.expand_policies(records, reserve=reserve)
        records = await self._expand_configuration(records, reserve=reserve)
        def expand(payload: Mapping) -> JsonValue:
            reference = native_user_input_reference(payload) or native_text_reference(payload) or payload_reference(payload)
            return payload if reference is None else _encode_persisted_domain(decode_execution_payload(payload, payloads))
        return tuple(_map_payloads(record, expand) for record in records)


__all__ = ["restore_native_text_payload", "select_native_text_reference", "expand_native_execution_content", "ExecutionContent", "expand_snapshot_execution_content", "expand_retained_execution_content", "snapshot_execution_content_size",
           ]
