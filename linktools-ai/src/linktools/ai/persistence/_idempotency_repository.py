#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable idempotency repository shared across resource domains."""

from ..core import (
    IdempotencyStatus,
    ResourceKind,
    validate_resource_id,
    validate_idempotency_key,
    validate_execution_request_key,
)
from ..errors import AIError, ErrorCode
from .contracts import IdempotencyRecord
from ._plan import PersistenceDomain
from .state import (
    StateStore,
    StateTransaction,
)
from ._repository_common import (
    ResourceRepository as _ResourceRepository,
    replace_checked as _replace_checked,
    require_tenant as _require_tenant,
)


class IdempotencyRepositoryImpl(_ResourceRepository[IdempotencyRecord]):
    def __init__(
        self,
        store: StateStore,
        *,
        namespace: str,
        tenant_id: str,
        domain: PersistenceDomain,
    ) -> None:
        super().__init__(
            store,
            namespace=namespace,
            tenant_id=tenant_id,
            domain=domain,
            kind="idempotency",
            resource_kind=ResourceKind.EXECUTION
            if domain is PersistenceDomain.EXECUTION
            else ResourceKind.EVALUATION,
            value_type=IdempotencyRecord,
        )

    def _require_resource_kind(self, record: IdempotencyRecord) -> None:
        if record.resource_kind is not self._resource_kind:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_repository", "reason": "idempotency_resource_kind_mismatch"},
            )

    def _identity_key(self, scope: str, key: str) -> tuple[str, str]:
        validate_key = (validate_execution_request_key if self._resource_kind is ResourceKind.EXECUTION
                        else validate_idempotency_key)
        return validate_resource_id(scope), validate_key(key)

    async def reserve(self, record: IdempotencyRecord) -> IdempotencyRecord:
        _require_tenant(record, self._tenant_id)
        self._require_resource_kind(record)
        identity = self._identity_key(record.scope, record.idempotency_key)
        try:
            await self._insert(
                await self._stored_content("idempotency", identity, record, state=record.status.value)
            )
            return record
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_CONFLICT:
                raise
            stored = await self._record(self._key(self._kind, identity))
            existing = None if stored is None else await self._decode(stored, IdempotencyRecord)
            if existing is not None and _same_idempotency(existing, record):
                return existing
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def get(
        self,
        scope: str,
        idempotency_key: str,
        *,
        tenant_id: str,
    ) -> IdempotencyRecord | None:  # type: ignore[override]
        if tenant_id != self._tenant_id:
            return None
        record = await self._record(self._key(self._kind, self._identity_key(scope, idempotency_key)))
        return None if record is None else await self._decode(record, IdempotencyRecord)

    async def list_by_resource(
        self, resource_kind: ResourceKind, resource_id: str, *, tenant_id: str
    ) -> tuple[IdempotencyRecord, ...]:
        if tenant_id != self._tenant_id:
            return ()
        records = await self._records(
            self._kind,
            scope=self._scope(
                "idempotency", "resource", [resource_kind.value, resource_id]
            ),
        )
        values = [await self._decode(record, self._value_type) for record in records]
        return tuple(values)

    async def compare_and_swap(
        self,
        scope: str,
        idempotency_key: str,
        *,
        tenant_id: str,
        expected_status: IdempotencyStatus,
        next_record: IdempotencyRecord,
    ) -> IdempotencyRecord:  # type: ignore[override]
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        _require_tenant(next_record, self._tenant_id)
        self._require_resource_kind(next_record)
        if next_record.scope != scope or next_record.idempotency_key != idempotency_key:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        identity = self._identity_key(scope, idempotency_key)

        async def mutate(transaction: StateTransaction) -> IdempotencyRecord:
            current_record = await transaction.get_record(
                self._key(self._kind, identity)
            )
            if current_record is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            current = await self._decode(current_record, IdempotencyRecord)
            if current.status is not expected_status:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            await _replace_checked(
                transaction,
                await self._projected_content(current_record, next_record),
                current_record.storage_revision,
            )
            return next_record

        return await self._store.mutate(mutate)

def _same_idempotency(left: IdempotencyRecord, right: IdempotencyRecord) -> bool:
    return (
        _same_idempotency_identity(left, right)
        and left.resource_id == right.resource_id
    )

def _same_idempotency_identity(
    left: IdempotencyRecord, right: IdempotencyRecord
) -> bool:
    """Compare only the immutable request identity, never a candidate resource id."""
    return (
        left.scope == right.scope
        and left.idempotency_key == right.idempotency_key
        and left.request_digest == right.request_digest
        and left.resource_kind is right.resource_kind
    )


__all__ = ["IdempotencyRepositoryImpl"]
