#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable plan projection over the existing optimistic state store."""

from collections.abc import Awaitable, Callable, Mapping
from ..core.planning import PlanItem, PlanOwnerKind

from linktools.core import environ

from ..core import (
    JsonValue,
    validate_tenant_id,
    validate_resource_id,
)
from ..errors import AIError, ErrorCode
from .state import StateStore, StateTransaction, StoredRecord, record_key

_logger = environ.get_logger("ai.persistence.planning")
_OWNER_KINDS = frozenset({"session", "execution"})
_KIND = "agent_plan"
_VERSION = 1

class PlanStateStore:
    """Persist one complete plan through the existing optimistic state store."""

    def __init__(
        self,
        store: StateStore,
        *,
        namespace: str,
        tenant_id: str,
        owner_kind: PlanOwnerKind,
        owner_id: str,
        _before_edit: Callable[[StateTransaction], Awaitable[None]] | None = None,
    ) -> None:
        if (
            not isinstance(owner_kind, str)
            or owner_kind not in _OWNER_KINDS
            or not isinstance(owner_id, str)
            or not owner_id
        ):
            raise ValueError("plan owner is invalid")
        validate_resource_id(owner_id)
        self._store = store
        self._before_edit = _before_edit
        validate_tenant_id(tenant_id)
        self._owner_kind = owner_kind
        self._owner_id = owner_id
        domain = "conversation" if owner_kind == "session" else "execution"
        self._key = record_key(
            namespace,
            tenant_id,
            domain,
            _KIND,
            (owner_kind, owner_id),
        )

    @property
    def owner_kind(self) -> PlanOwnerKind:
        return self._owner_kind

    @property
    def owner_id(self) -> str:
        return self._owner_id

    async def _read_plan(self) -> tuple[list[PlanItem], int]:
        record = await self._store.read(
            lambda transaction: transaction.get_record(self._key)
        )
        return _decode_payload(record)

    async def get_items(self) -> list[PlanItem]:
        return (await self._read_plan())[0]

    async def get_plan(self) -> dict[str, JsonValue]:
        items, revision = await self._read_plan()
        return {
            "items": [_item_payload(item) for item in items],
            "revision": revision,
        }

    async def write_plan(
        self,
        items: list[PlanItem],
    ) -> dict[str, JsonValue]:
        values = _validated_items(items)
        _previous, current, revision = await self.edit_items(
            lambda _current: values
        )
        return {
            "items": [_item_payload(item) for item in current],
            "revision": revision,
        }

    async def edit_items(
        self,
        edit: Callable[[list[PlanItem]], list[PlanItem]],
    ) -> tuple[list[PlanItem], list[PlanItem], int]:
        observed: tuple[list[PlanItem], list[PlanItem], int] | None = None

        async def mutate(
            transaction: StateTransaction,
        ) -> tuple[list[PlanItem], list[PlanItem], int]:
            nonlocal observed
            if self._before_edit is not None:
                await self._before_edit(transaction)
            current = await transaction.get_record(self._key)
            current_items, current_revision = _decode_payload(current)
            values = _validated_items(edit(list(current_items)))
            revision = current_revision
            if current_items != values:
                revision += 1
                next_record = self._record(values, current)
                if current is None:
                    await transaction.insert_record(next_record)
                elif not await transaction.replace_record(
                    next_record,
                    expected_storage_revision=current.storage_revision,
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                _logger.debug(
                    "runtime plan replaced: owner_kind=%s owner_id=%s revision=%s items=%s",
                    self._owner_kind,
                    self._owner_id,
                    revision,
                    len(values),
                )
            observed = (current_items, values, revision)
            return observed

        try:
            return await self._store.mutate(mutate)
        except AIError as error:
            # A later generation may have written identical items. In a
            # fenced edit, value equality cannot prove this write committed.
            if self._before_edit is not None or error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or observed is None:
                raise
            current, revision = await self._read_plan()
            if current == observed[1]:
                return observed[0], current, revision
            raise

    def _record(
        self,
        items: list[PlanItem],
        current: StoredRecord | None,
    ) -> StoredRecord:
        return StoredRecord(
            key=self._key,
            scope_key=None,
            parent_key=None,
            kind=_KIND,
            sort_key=self._key,
            state=None,
            storage_revision=1 if current is None else current.storage_revision + 1,
            lease_owner=None,
            lease_fence=0,
            lease_expires_at=None,
            data={
                "version": _VERSION,
                "items": [_item_payload(item) for item in items],
            },
        )


def _decode_payload(record: StoredRecord | None) -> tuple[list[PlanItem], int]:
    if record is None:
        return [], 0
    if (
        record.kind != _KIND
        or isinstance(record.storage_revision, bool)
        or not isinstance(record.storage_revision, int)
        or record.storage_revision < 1
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "planning_state", "reason": "planning_record_kind_or_revision_invalid"},
        )
    data = record.data
    if not isinstance(data, Mapping) or set(data) != {"version", "items"}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "planning_state", "reason": "planning_payload_fields_invalid"},
        )
    version = data["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "planning_state", "reason": "planning_payload_version_invalid"},
        )
    if version != _VERSION:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    raw_items = data["items"]
    if not isinstance(raw_items, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "planning_state", "reason": "planning_items_not_array"},
        )
    try:
        decoded_items: list[PlanItem] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "planning_state", "reason": "planning_item_not_object"},
                )
            if set(item) != {"content", "status"}:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "planning_state", "reason": "planning_item_fields_invalid"},
                )
            decoded_items.append(PlanItem(item["content"], item["status"]))
        items = _validated_items(decoded_items)
    except (KeyError, TypeError, ValueError, AIError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "planning_state", "reason": "planning_item_decode_failed"},
        ) from error
    return items, record.storage_revision


def _validated_items(items: list[PlanItem]) -> list[PlanItem]:
    if not isinstance(items, list):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    values: list[PlanItem] = []
    for item in items:
        if not isinstance(item, PlanItem):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not isinstance(item.content, str) or not isinstance(item.status, str):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if item.status not in {
            "pending",
            "in_progress",
            "completed",
            "cancelled",
        }:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not item.content.strip():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        values.append(PlanItem(item.content, item.status))
    return values


def _item_payload(item: PlanItem) -> dict[str, JsonValue]:
    return {"content": item.content, "status": item.status}




__all__ = ["PlanStateStore"]
