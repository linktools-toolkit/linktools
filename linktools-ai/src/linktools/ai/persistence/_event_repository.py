#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution event stream repository."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from linktools.core import environ
from ..core import (
    JsonValue,
    Page,
)
from ..errors import AIError, ErrorCode
from .codec import decode_execution_event_control, encode_envelope, encode_domain, decode_envelope
from .contracts import (
    ExecutionEventAppend,
    ExecutionEventRecord,
)
from ._plan import PersistenceDomain
from .state import (
    FactQuery,
    StateStore,
    StateTransaction,
    StoredFact,
    stream_key,
)
from ._repository_common import (
    RepositoryBase as _RepositoryBase,
    replace_checked as _replace_checked,
    require_repository_tenant as _require_repository_tenant,
    validate_page_limit as _validate_page_limit,
)

_logger = environ.get_logger("ai.runtime.state.repositories")


class EventRepositoryImpl(_RepositoryBase):
    def __init__(self, store: StateStore, *, namespace: str, tenant_id: str) -> None:
        super().__init__(
            store,
            namespace=namespace,
            tenant_id=tenant_id,
            domain=PersistenceDomain.EXECUTION,
        )

    async def append_many(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        events: Sequence[ExecutionEventAppend],
        expected_event_seq: int | None = None,
    ) -> tuple[ExecutionEventRecord, ...]:
        _require_repository_tenant(tenant_id, self._tenant_id)
        if not events:
            return ()
        result = await self._store.mutate(
            lambda transaction: self.append_many_in_transaction(
                transaction,
                execution_id,
                tenant_id=tenant_id,
                events=events,
                expected_event_seq=expected_event_seq,
            )
        )
        _logger.debug(
            "execution events appended: execution=%s count=%s last_sequence=%s",
            execution_id,
            len(events),
            result[-1].event_seq,
        )
        return result

    async def append_many_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
        events: Sequence[ExecutionEventAppend],
        expected_event_seq: int | None = None,
    ) -> tuple[ExecutionEventRecord, ...]:
        _require_repository_tenant(tenant_id, self._tenant_id)
        if not events:
            return ()
        if any(
            not isinstance(event.event_type, str) for event in events
        ):
            raise TypeError("event repository requires a string event type")
        if any(not isinstance(event.payload, Mapping) for event in events):
            raise TypeError("event payload must be a mapping")
        key = self._key("execution", (execution_id,))
        stream = stream_key(
            self._namespace,
            self._tenant_id,
            self._domain.value,
            "execution",
            (execution_id,),
        )
        current = await transaction.get_record(key)
        if current is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        identity, event_seq, revision = decode_execution_event_control(current.data)
        if current.kind != "execution" or identity != execution_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_repository", "reason": "append_execution_row_identity_mismatch"},
            )
        if expected_event_seq is not None and event_seq != expected_event_seq:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        now = await transaction.now()
        first_sequence = event_seq + 1
        last_sequence = event_seq + len(events)
        # Audit publication changes no execution facts or content owners. Keep
        # their original wire representation, including all terminal fields.
        envelope = decode_envelope(current.data)
        payload = envelope.value["payload"]
        data = encode_envelope({**envelope.value, "payload": {**payload, "fields": {
            **payload["fields"], "event_seq": last_sequence,
            "revision": revision + len(events), "updated_at": encode_domain(now),
        }}})
        await _replace_checked(transaction, replace(current, data=data,
            storage_revision=current.storage_revision + 1), current.storage_revision)
        facts = tuple(
            StoredFact(
                stream,
                first_sequence + index,
                key,
                event.event_type,
                None,
                None,
                event.payload,
            )
            for index, event in enumerate(events)
        )
        await transaction.insert_facts(facts)
        return tuple(
            ExecutionEventRecord(
                execution_id,
                first_sequence + index,
                event.event_type,
                event.payload,
            )
            for index, event in enumerate(events)
        )

    async def append_next(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        event_type: str,
        payload: object,
    ) -> ExecutionEventRecord:
        values = await self.append_many(
            execution_id,
            tenant_id=tenant_id,
            events=(ExecutionEventAppend(event_type, _event_payload(payload)),),
            expected_event_seq=None,
        )
        return values[0]

    async def append_expected(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_event_seq: int,
        event_type: str,
        payload: object,
    ) -> ExecutionEventRecord:
        values = await self.append_many(
            execution_id,
            tenant_id=tenant_id,
            events=(ExecutionEventAppend(event_type, _event_payload(payload)),),
            expected_event_seq=expected_event_seq,
        )
        return values[0]

    async def list(
        self, execution_id: str, *, tenant_id: str, after_event_seq: int, limit: int
    ) -> Page[ExecutionEventRecord]:
        if tenant_id != self._tenant_id:
            return Page(())
        _validate_page_limit(limit)
        stream = stream_key(
            self._namespace,
            self._tenant_id,
            self._domain.value,
            "execution",
            (execution_id,),
        )
        values = await self._store.read(
            lambda transaction: transaction.list_facts(
                FactQuery(
                    stream,
                    after_sequence=after_event_seq,
                    limit=min(limit + 1, 1000),
                )
            )
        )
        if limit == 1000 and len(values) == 1000:
            extra = await self._store.read(
                lambda transaction: transaction.list_facts(
                    FactQuery(
                        stream,
                        after_sequence=values[-1].sequence,
                        limit=1,
                    )
                )
            )
            if extra:
                values = (*values, extra[0])
        items = tuple(
            ExecutionEventRecord(
                execution_id,
                value.sequence,
                value.kind,
                value.data,
            )
            for value in values[:limit]
        )
        return Page(
            items, str(items[-1].event_seq) if len(values) > limit and items else None
        )

def _event_payload(value: object) -> Mapping[str, JsonValue]:
    if isinstance(value, Mapping):
        return value  # type: ignore[return-value]
    return {"value": value}  # type: ignore[dict-item]


__all__ = ["EventRepositoryImpl"]
