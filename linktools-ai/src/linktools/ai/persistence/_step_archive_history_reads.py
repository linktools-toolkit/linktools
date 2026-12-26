#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step archive history and trace read projection owner."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from pydantic_ai.messages import ModelMessage
from ..errors import AIError, ErrorCode
from .codec import _decode_step_envelope
from ._plan import PersistenceDomain
from ._step_contracts import (
    AgentRunHistoryCapture,
    AgentRunRecord,
    StepEvent,
)
from .state import (
    FactQuery,
    FactReader,
    RecordQuery,
    StateTransaction,
    StoredFact,
    StoredRecord,
    require_no_run_history_lock,
)

if TYPE_CHECKING:
    from ._step_archive import StateStepArchive


class _StepArchiveHistoryReads:
    """Own committed and staged history projections, using the existing archive authority."""

    def __init__(self, archive: "StateStepArchive") -> None:
        self._archive = archive

    async def _captured_history_events(
        self, transaction: StateTransaction, agent_run_id: str, event_high_water: int,
    ) -> list[tuple[int, StepEvent]]:
        facts = await self._archive.read_event_facts(transaction, FactQuery(
            self._archive._stream(agent_run_id, "event"), after_sequence=0, limit=event_high_water,
        )) if event_high_water else ()
        if len(facts) != event_high_water:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "captured_event_count_mismatch"},
            )
        events: list[tuple[int, StepEvent]] = []
        for sequence, fact in enumerate(facts, 1):
            event = _decode_step_envelope(fact.data)
            if fact.sequence != sequence or not isinstance(event, StepEvent) or event.agent_run_id != agent_run_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "captured_event_sequence_or_owner_mismatch"},
                )
            events.append((sequence, event))
        return events

    async def read_history_associations(
        self, *, agent_run_id: str, message_seqs: Sequence[int],
        tool_call_ids: Sequence[str], event_high_water: int,
    ) -> list[StepEvent]:
        """Resolve bounded immutable event references at a captured event cutoff."""
        require_no_run_history_lock("StateStepArchive.read_history_associations")
        if self._archive._trace_events is not None:
            return await self._read_sql_history_associations(agent_run_id=agent_run_id,
                message_seqs=message_seqs, tool_call_ids=tool_call_ids, event_high_water=event_high_water)
        keys = tuple(dict.fromkeys((
            *(self._archive._history_association_key(agent_run_id, "response", str(value)) for value in message_seqs),
            *(self._archive._history_association_key(agent_run_id, kind, value)
              for value in tool_call_ids
              for kind in ("TOOL_CALL_STARTED", "TOOL_CALL_SUCCEEDED", "TOOL_CALL_FAILED")),
        )))
        if not keys:
            return []

        async def read(transaction: StateTransaction) -> list[StepEvent]:
            selected: dict[int, StepEvent] = {}
            coverage_key = self._archive._history_association_key(agent_run_id, "coverage", "event")
            records = await transaction.get_records((*keys, coverage_key))
            coverage = self._archive._history_association_coverage(agent_run_id, records.get(coverage_key))
            if coverage < event_high_water:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "event_association_coverage_below_high_water"},
                )

            async def resolve(
                index_keys: Sequence[bytes], indexed: Mapping[bytes, StoredRecord] | None = None,
            ) -> None:
                if indexed is None:
                    indexed = await transaction.get_records(index_keys)
                locators: list[tuple[bytes, StoredRecord, int]] = []
                for key in index_keys:
                    record = indexed.get(key)
                    if record is None:
                        continue
                    sequence = record.data.get("sequence")
                    if record.kind != "history_association" or isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "history_association_sequence_invalid"},
                        )
                    if sequence > event_high_water:
                        continue
                    locators.append((key, record, sequence))
                missing = sorted({sequence for _, _, sequence in locators if sequence not in selected})
                for offset in range(0, len(missing), 32):
                    facts = await self._read_selected_history_facts(transaction, agent_run_id, missing[offset:offset + 32])
                    for sequence, fact in facts.items():
                        event = _decode_step_envelope(fact.data)
                        if not isinstance(event, StepEvent) or event.agent_run_id != agent_run_id:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "step_archive", "reason": "selected_event_owner_or_type_mismatch"},
                            )
                        selected[sequence] = event
                    del facts, fact
                for key, record, sequence in locators:
                    event = selected[sequence]
                    if self._archive._history_association_records(agent_run_id, ((sequence, event),)).get(key) != record:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "reconstructed_history_association_mismatch"},
                        )

            await resolve(keys, records)
            requests = tuple(dict.fromkeys(
                event.metadata["linktools.ai.model_request_seq"]
                for event in selected.values()
                if "linktools.ai.model_request_seq" in event.metadata
            ))
            await resolve(tuple(
                self._archive._history_association_key(agent_run_id, f"request:{kind}", value)
                for value in requests
                for kind in ("MODEL_REQUEST_STARTED", "MODEL_REQUEST_SUCCEEDED", "MODEL_REQUEST_FAILED", "MODEL_REQUEST_CANCELLED")
            ))
            return [selected[sequence] for sequence in sorted(selected)]

        return await self._archive._store.read(read)

    async def _read_sql_history_associations(
        self, *, agent_run_id: str, message_seqs: Sequence[int],
        tool_call_ids: Sequence[str], event_high_water: int,
    ) -> list[StepEvent]:
        """Resolve response/tool events, then their raw request identities at one cutoff."""
        require_no_run_history_lock("StateStepArchive.read_history_associations")
        if not message_seqs and not tool_call_ids:
            return []

        if self._archive._trace_events is None:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        async def read(transaction: StateTransaction) -> list[StepEvent]:
            facts = await self._archive._trace_events.history_associations(
                transaction, agent_run_id, event_stream=self._archive._stream(agent_run_id, "event"),
                high_water=event_high_water, message_identities=tuple(map(str, message_seqs)),
                tool_call_ids=tool_call_ids)
            return [_decode_step_envelope(fact.data) for fact in facts]
        return await self._archive._store.read(read)

    async def _read_selected_history_facts(
        self, transaction: StateTransaction, agent_run_id: str, ordered: Sequence[int],
    ) -> dict[int, StoredFact]:
        """Read a sorted window of selected identities without including gaps."""
        if isinstance(transaction, FactReader):
            facts = await self._archive.read_event_facts(transaction, FactQuery(self._archive._stream(agent_run_id, "event")), sequences=ordered)
            if [fact.sequence for fact in facts] != list(ordered):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "selected_history_sequence_mismatch"},
                )
            return {fact.sequence: fact for fact in facts}
        selected: dict[int, StoredFact] = {}
        offset = 0
        while offset < len(ordered):
            end = offset + 1
            while end < len(ordered) and ordered[end] == ordered[end - 1] + 1:
                end += 1
            facts = await transaction.list_facts(FactQuery(
                self._archive._stream(agent_run_id, "event"),
                after_sequence=ordered[offset] - 1, limit=end - offset,
            ))
            if [fact.sequence for fact in facts] != list(ordered[offset:end]):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "selected_history_page_sequence_mismatch"},
                )
            selected.update((fact.sequence, fact) for fact in facts)
            offset = end
        return selected

    async def list_trace_events(
        self, *, agent_run_id: str, event_high_water: int,
        after_timestamp: datetime | None, after_sequence: int, limit: int,
        model_request_seq: int | None = None, step_index: int | None = None,
        tool_call_id: str | None = None, model_requests_only: bool = False,
    ) -> list[tuple[int, StepEvent]]:
        """Read immutable events in timestamp order using their derived locators."""
        require_no_run_history_lock("StateStepArchive.list_trace_events")
        if self._archive._trace_events is not None:
            return await self._list_sql_trace_events(agent_run_id=agent_run_id, event_high_water=event_high_water,
                after_timestamp=after_timestamp, after_sequence=after_sequence, limit=limit,
                model_request_seq=model_request_seq, step_index=step_index, tool_call_id=tool_call_id,
                model_requests_only=model_requests_only)
        if event_high_water < 0 or after_sequence < 0 or limit < 1:
            raise AIError(ErrorCode.CURSOR_INVALID)
        after_sort_key = (
            None if after_timestamp is None else
            f"trace:{after_timestamp.astimezone(timezone.utc).isoformat(timespec='microseconds')}:{after_sequence:020d}".encode("ascii")
        )

        if event_high_water == 0:
            return []
        filtered = model_requests_only or any(value is not None for value in (model_request_seq, step_index, tool_call_id))

        def matches(sequence: int, event: StepEvent) -> bool:
            kinds = ("MODEL_REQUEST_",) if model_requests_only else ("MODEL_REQUEST_", "TOOL_CALL_")
            if not event.event_type.startswith(kinds):
                return False
            request = event.metadata.get("linktools.ai.model_request_seq")
            if request is not None and (not request.isdigit() or int(request) < 1):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "association_request_sequence_invalid"},
                )
            return not (
                model_request_seq is not None and (request is None or int(request) != model_request_seq)
                or step_index is not None and event.step_index != step_index
                or tool_call_id is not None and event.tool_call_id != tool_call_id
                or after_timestamp is not None and (event.timestamp, sequence) <= (after_timestamp, after_sequence)
            )

        async def scan_captured(transaction: StateTransaction) -> list[tuple[int, StepEvent]]:
            events = await self._captured_history_events(transaction, agent_run_id, event_high_water)
            expected = self._archive._history_association_records(agent_run_id, events)
            records = await transaction.get_records(tuple(
                key for key, record in expected.items() if record.sort_key.startswith(b"trace:")
            ))
            for key, record in expected.items():
                if record.sort_key.startswith(b"trace:") and records.get(key) != record:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "captured_trace_association_mismatch"},
                    )
            result: list[tuple[int, StepEvent]] = []
            for sequence, event in events:
                if matches(sequence, event):
                    result.append((sequence, event))
            result.sort(key=lambda value: (value[1].timestamp, value[0]))
            return result[:limit]

        async def read(transaction: StateTransaction) -> list[tuple[int, StepEvent]]:
            coverage_record = await transaction.get_record(
                self._archive._history_association_key(agent_run_id, "coverage", "event"),
            )
            coverage = self._archive._history_association_coverage(agent_run_id, coverage_record)
            if coverage < event_high_water:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "trace_association_coverage_below_high_water"},
                )
            if filtered:
                return await scan_captured(transaction)
            records = await transaction.list_records(RecordQuery(
                parent_key=self._archive._agent_run_key(agent_run_id), kind="history_association",
                sort_key_prefix=b"trace:", after_sort_key=after_sort_key,
                limit=limit,
            ))
            sequences: list[int] = []
            for record in records:
                sequence = record.data.get("sequence")
                if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "trace_association_sequence_invalid"},
                    )
                if sequence > event_high_water:
                    return await scan_captured(transaction)
                sequences.append(sequence)
            result: list[tuple[int, StepEvent]] = []
            start = 0
            while start < len(sequences):
                window_end = start
                while window_end < len(sequences):
                    end = window_end + 1
                    while (end < len(sequences) and end - window_end < 32
                           and sequences[end] == sequences[end - 1] + 1):
                        end += 1
                    # Do not split an already contiguous read to fill a window.
                    if end - start > 32:
                        break
                    window_end = end
                window = sequences[start:window_end]
                ordered = sorted(set(window))
                selected = await self._read_selected_history_facts(transaction, agent_run_id, ordered)
                for index, sequence in enumerate(window, start):
                    record, fact = records[index], selected[sequence]
                    event = _decode_step_envelope(fact.data)
                    if (not isinstance(event, StepEvent) or event.agent_run_id != agent_run_id
                            or record.sort_key != f"trace:{event.timestamp.astimezone(timezone.utc).isoformat(timespec='microseconds')}:{sequence:020d}".encode("ascii")
                            or not matches(sequence, event)):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "trace_association_event_or_sort_key_mismatch"},
                        )
                    result.append((sequence, event))
                del selected, fact
                start = window_end
            return result

        return await self._archive._store.read(read)

    async def list_turn_trace_events(
        self, *, turn_id: str, high_water: int | None, after_timestamp: datetime | None,
        after_sequence: int, limit: int,
    ) -> tuple[int, list[tuple[int, StepEvent]]]:
        """Capture the exact canonical run and a bounded Trace page."""
        require_no_run_history_lock("StateStepArchive.list_turn_trace_events")
        if self._archive._trace_events is None:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)

        async def read(transaction: StateTransaction) -> tuple[int, list[tuple[int, StepEvent]]]:
            head = high_water
            if head is None:
                head = await transaction.get_sequence(self._archive._stream(turn_id, "event"))
            facts = await self._archive._trace_events.select(
                transaction, turn_id, high_water=head, after_timestamp=after_timestamp,
                after_sequence=after_sequence, limit=limit,
            )
            return head, [(fact.sequence, _decode_step_envelope(fact.data)) for fact in facts]

        return await self._archive._store.read(read)

    @property
    def has_turn_trace(self) -> bool:
        return self._archive._trace_events is not None

    async def _list_sql_trace_events(
        self, *, agent_run_id: str, event_high_water: int,
        after_timestamp: datetime | None, after_sequence: int, limit: int,
        model_request_seq: int | None = None, step_index: int | None = None,
        tool_call_id: str | None = None, model_requests_only: bool = False,
    ) -> list[tuple[int, StepEvent]]:
        """Filter before limiting, with stable timestamp/sequence pagination."""
        require_no_run_history_lock("StateStepArchive.list_trace_events")
        if event_high_water < 0 or after_sequence < 0 or limit < 1:
            raise AIError(ErrorCode.CURSOR_INVALID)
        if event_high_water == 0:
            return []
        if self._archive._trace_events is None:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        async def read(transaction: StateTransaction) -> list[tuple[int, StepEvent]]:
            facts = await self._archive._trace_events.select(transaction, agent_run_id, high_water=event_high_water,
                after_timestamp=after_timestamp, after_sequence=after_sequence, limit=limit,
                model_request_seq=model_request_seq, step_index=step_index, tool_call_id=tool_call_id,
                model_requests_only=model_requests_only)
            return [(fact.sequence, _decode_step_envelope(fact.data)) for fact in facts]
        return await self._archive._store.read(read)

    async def capture_history(
        self, agent_run_ids: Sequence[str], *, include_pending: bool = False,
    ) -> Mapping[str, AgentRunHistoryCapture]:
        """Read run identities and all observable high waters in one snapshot."""
        require_no_run_history_lock("StateStepArchive.capture_history")
        self._archive._ensure_open()
        if self._archive._runtime_domain is not PersistenceDomain.TRACE:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "step_archive", "reason": "trace_archive_required_for_history_capture"},
            )
        run_ids = tuple(dict.fromkeys(agent_run_ids))
        if not run_ids:
            return {}
        registrations = await self._archive.read_run_registrations(run_ids)
        keys = tuple(key for run_id in run_ids for key in (
            self._archive._agent_run_key(run_id), self._archive._history.head_key(run_id),
        ))
        sequence_keys = tuple(key for run_id in run_ids for key in (
            self._archive._stream(run_id, "event"), self._archive._stream(run_id, "interaction"),
        ))

        pending_loaders = {}

        async def read(transaction: StateTransaction) -> Mapping[str, AgentRunHistoryCapture]:
            records: dict[bytes, StoredRecord] = {}
            for offset in range(0, len(run_ids), 64):
                records.update(await self._archive.read_run_records(
                    transaction, keys[offset * 2:(offset + 64) * 2], registrations=registrations,
                    sequence_keys=sequence_keys[offset * 2:(offset + 64) * 2],
                ))
            sequences = await transaction.get_sequences(sequence_keys)
            captured: dict[str, AgentRunHistoryCapture] = {}
            for run_id in run_ids:
                owner = records.get(self._archive._agent_run_key(run_id))
                head_record = records.get(self._archive._history.head_key(run_id))
                event_count = sequences.get(self._archive._stream(run_id, "event"), 0)
                interaction_count = sequences.get(self._archive._stream(run_id, "interaction"), 0)
                if owner is None:
                    if head_record is not None or event_count or interaction_count:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "orphan_run_history_records"},
                        )
                    captured[run_id] = AgentRunHistoryCapture(None, 0, 0, 0)
                    continue
                run = _decode_step_envelope(owner.data)
                if not isinstance(run, AgentRunRecord) or run.agent_run_id != run_id or head_record is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "run_history_record_or_head_invalid"},
                    )
                head = self._archive._history.decode_head(head_record)
                pending_parts, pending_keys = (
                    await self._archive._history.capture_pending_in_transaction(transaction, head)
                    if include_pending else ((), ())
                )
                captured[run_id] = AgentRunHistoryCapture(
                    run, event_count, head.message_count, interaction_count,
                    head.pending, pending_keys, pending_parts,
                )
                if include_pending and head.pending is not None:
                    pending_loaders[run_id] = await self._archive._history.capture_pending_message(head.pending, pending_parts)
            return captured

        captured = await self._archive._history.read_content(lambda: self._archive._store.read(read)) if include_pending else await self._archive._store.read(read)
        return {run_id: (replace(value, pending_message=await pending_loaders[run_id]())
                         if run_id in pending_loaders else value) for run_id, value in captured.items()}

    async def read_pending_message(self, capture: AgentRunHistoryCapture) -> ModelMessage | None:
        """Resolve the immutable tail body retained by a committed capture."""
        require_no_run_history_lock("StateStepArchive.read_pending_message")
        if capture.pending_message is not None or capture.pending is None:
            return capture.pending_message
        return await self._archive._history.read_pending_message(capture.pending, capture.pending_parts)

    async def list_event_range(
        self, *, agent_run_id: str, start: int, end: int, verify_native_source: bool = False,
    ) -> list[StepEvent]:
        """Read only the requested zero-based half-open committed event range."""
        require_no_run_history_lock("StateStepArchive.list_event_range")
        if start < 0 or end < start:
            raise AIError(ErrorCode.CURSOR_INVALID)
        if start == end:
            return []
        facts = await self._archive._store.read(lambda transaction: self._archive.read_event_facts(transaction, FactQuery(
            self._archive._stream(agent_run_id, "event"), after_sequence=start, limit=end - start,
        ), full_source=verify_native_source))
        events: list[StepEvent] = []
        for sequence, fact in enumerate(facts, start + 1):
            event = _decode_step_envelope(fact.data)
            if fact.sequence != sequence or not isinstance(event, StepEvent) or event.agent_run_id != agent_run_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "event_range_sequence_or_owner_mismatch"},
                )
            events.append(event)
        if len(events) != end - start:
            raise AIError(ErrorCode.CURSOR_INVALID)
        return events
