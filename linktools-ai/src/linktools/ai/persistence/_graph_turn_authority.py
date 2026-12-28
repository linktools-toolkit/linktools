#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical Graph execution turn ownership and fencing."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from uuid import uuid4
from ..core import (
    ExecutionStatus,
    OperationLedgerRecord,
    ToolOperationStatus,
    agent_run_id,
)
from ..errors import AIError, ErrorCode
from .contracts import (
    ExecutionCancelRequestCommit,
    ExecutionEventAppend,
    ExecutionRecord,
    ExecutionRepository,
    ExecutionRecoveryState,
)
from ._execution_repository import ExecutionRepositoryImpl
from ._checkpoint_repositories import ToolRepositoryImpl
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    same_group as _same_group,
)
from .state import RecordQuery, StateGroupTransaction, StateStore, state_store_key

if TYPE_CHECKING:
    from ._session_turn_sql import SessionTurnKey, SqlSessionTurns
    from ._step_store import SqlStepStore
    from ._task_repository import TaskRepositoryImpl, _TaskGraphCancelOwner
    from ..task._graph import TaskLease

    _GraphLaunch = tuple[SqlSessionTurns, SessionTurnKey, int, TaskRepositoryImpl, TaskLease]


class GraphTurnAuthority:
    """Own the live/cold canonical Graph turn fence and linked task lease checks."""

    def __init__(self, execution: ExecutionRepository, *, namespace: str, tools: object | None) -> None:
        self._execution = execution
        self._namespace = namespace
        self._tenant_id = execution.tenant_id
        self._tools = tools

    def turn_owner(self, turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int):
        """The linked row and active Session slot are the Graph turn lease authority."""
        from sqlalchemy import select

        binding = turns._transcript_write_binding
        if (type(self._execution) is not ExecutionRepositoryImpl
                or turns._scope != state_store_key(self._namespace, self._tenant_id, "regenerable-session")
                or binding is None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        store = binding[0]
        if not _same_group((self._execution.state_store, store)):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        if generation < 1:
            raise ValueError("Graph turn generation must be positive")
        sessions, rows = turns._sessions, turns._turns
        values = turns._turn_values(key)
        occupied = select(sessions.c.active_turn_id).filter_by(
            **turns._session_values(key.session_id), active_turn_id=values["turn_id"],
        ).exists()
        predicate = (
            *(rows.c[name] == value for name, value in values.items()),
            rows.c.generation == generation,
            rows.c.request_json["graph_execution"].as_string() == key.turn_id,
        )
        return store, predicate, occupied

    def launch_stores(
        self, execution_id: str, launch: "tuple[SqlSessionTurns, SessionTurnKey, int, TaskRepositoryImpl, TaskLease | _TaskGraphCancelOwner]",
    ) -> tuple[StateStore, StateStore]:
        from ._task_repository import TaskRepositoryImpl

        turns, key, generation, task_repository, lease = launch
        store, _, _ = self.turn_owner(turns, key, generation)
        if (type(task_repository) is not TaskRepositoryImpl or key.turn_id != execution_id
                or lease.tenant_id != self._tenant_id):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not _same_group((store, task_repository.state_store)):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        return store, task_repository.state_store

    def producer_boundary(
        self, *, turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int, cancelling: bool = False,
    ) -> tuple[StateStore, Callable[[StateGroupTransaction], Awaitable[None]]]:
        """Return the exact linked live turn fence for a producer's grouped write."""
        store, predicate, occupied = self.turn_owner(turns, key, generation)
        row = turns._turns

        async def guard(group: StateGroupTransaction) -> None:
            async def write(session):
                result = await session.execute(row.update().where(
                    *predicate, occupied, row.c.state == ("cancelling" if cancelling else "accepted"),
                    row.c.lease_until > turns._now,
                ).values(lease_until=row.c.lease_until))
                if result.rowcount != 1:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)

            await group.transaction(store).run_sql(turns._context, write)

        return store, guard

    async def guard_launch(
        self, group: StateGroupTransaction, execution_id: str, launch: "_GraphLaunch",
    ) -> None:
        turns, key, generation, task_repository, lease = launch
        _, guard = self.producer_boundary(turns=turns, key=key, generation=generation)
        await guard(group)
        await task_repository._guard_bound_execution_in_transaction(
            group.transaction(task_repository.state_store), lease, execution_id=execution_id,
        )

    async def renew_turn(
        self, *, turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int,
        lease_seconds: int, cancelling: bool = False,
    ) -> bool:
        from sqlalchemy import case

        if lease_seconds < 1:
            raise ValueError("the turn lease must be positive")
        _, predicate, occupied = self.turn_owner(turns, key, generation)
        row = turns._turns
        expires = turns._now + lease_seconds

        async def renew(session):
            updated = await session.execute(row.update().where(
                *predicate, occupied, row.c.state == ("cancelling" if cancelling else "accepted"),
                row.c.lease_until > turns._now,
            ).values(lease_until=case((row.c.lease_until < expires, expires), else_=row.c.lease_until)))
            return updated.rowcount == 1

        return await turns._context.run_mutation(renew, domain="session.renew")

    async def request_cancel(
        self, commit: ExecutionCancelRequestCommit, *, turns: "SqlSessionTurns", key: "SessionTurnKey",
        generation: int, expected_status: ExecutionStatus, producer_generation: int | None,
        audit_events: Sequence[ExecutionEventAppend] = (),
    ) -> ExecutionRecord:
        """Stop both authorities or neither, without making an expired producer live."""
        if commit.execution_id != key.turn_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (expected_status not in {ExecutionStatus.PENDING_START, ExecutionStatus.STARTED}
                or (expected_status is ExecutionStatus.PENDING_START) != (producer_generation is None)
                or (producer_generation is not None
                    and (type(producer_generation) is not int or producer_generation < 0))):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        store, predicate, occupied = self.turn_owner(turns, key, generation)
        repository = cast(ExecutionRepositoryImpl, self._execution)
        execution_store = repository.state_store
        row = turns._turns

        async def stop(group: StateGroupTransaction) -> ExecutionRecord:
            tx = group.transaction(execution_store)
            if producer_generation:
                await repository.require_execution_producer_in_transaction(
                    tx, key.turn_id, expected_producer_generation=producer_generation, allow_cancelling=False,
                )
            execution = await repository.request_cancel_in_transaction(
                tx, commit, expected_status=expected_status, pending_events=audit_events,
            )
            if execution.producer_generation != (producer_generation or 0):
                raise AIError(ErrorCode.STORAGE_CONFLICT)

            async def cancel(session):
                updated = await session.execute(row.update().where(
                    *predicate, occupied, row.c.state == "accepted", row.c.lease_until > turns._now,
                ).values(state="cancelling"))
                if updated.rowcount != 1:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)

            await group.transaction(store).run_sql(turns._context, cancel)
            return execution

        return await execution_store.storage_group.mutate(_dedupe_stores((execution_store, store)), stop)

    async def guard_cold_task(
        self, group: StateGroupTransaction, repository: "TaskRepositoryImpl",
        authority: "TaskLease | _TaskGraphCancelOwner", *, execution_id: str,
    ) -> None:
        from ._task_repository import _TaskGraphCancelOwner

        task_tx = group.transaction(repository.state_store)
        if isinstance(authority, _TaskGraphCancelOwner):
            await repository._guard_cancelled_execution_in_transaction(task_tx, authority, execution_id=execution_id)
        else:
            await repository._guard_bound_execution_in_transaction(task_tx, authority, execution_id=execution_id)

    async def claim_expired_undispatched_turn(
        self, expected_execution: ExecutionRecord, *, turns: "SqlSessionTurns", key: "SessionTurnKey",
        generation: int, task_repository: "TaskRepositoryImpl", task_lease: "TaskLease",
        recovery_operation: OperationLedgerRecord, lease_seconds: int,
        _native_step: "SqlStepStore | None" = None,
    ) -> tuple[ExecutionRecord, int]:
        """Move the accepted turn to its recovering task without starting a model."""
        if lease_seconds < 1:
            raise ValueError("the turn lease must be positive")
        execution = expected_execution
        if (execution.execution_id != key.turn_id or execution.root_execution_id != key.turn_id
                or execution.session_id is not None or execution.parent_execution_id is not None
                or execution.parent_invocation_id is not None or not execution.requires_task_invocation_capture
                or execution.status is not ExecutionStatus.STARTED):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (execution.producer_generation != 0 or execution.producer_claim_id is not None
                or execution.agent_run_seq != 0 or execution.recovery_state is not ExecutionRecoveryState.ADMITTED
                or execution.recovery is None or execution.recovery.pending_tools is not None
                or execution.recovery.source_agent_run_id is not None
                or execution.restart_checkpoints != (_native_step is not None)
                or execution.history_seal_digest is not None):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        launch = (turns, key, generation, task_repository, task_lease)
        repository = self._execution
        execution_store = repository.state_store
        tools = None
        if _native_step is not None:
            from ._step_store import SqlStepStore

            tools = self._tools
            if (type(_native_step) is not SqlStepStore or type(tools) is not ToolRepositoryImpl
                    or execution.native_step_source is None or execution.native_step_source != _native_step.backup_source):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            turns._require_checkpoint_store(_native_step)
            if not _same_group((execution_store, tools.state_store)):
                raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        stores = _dedupe_stores((execution_store, *self.launch_stores(key.turn_id, launch),
                                 *((tools.state_store,) if tools is not None else ())))
        store, predicate, occupied = self.turn_owner(turns, key, generation)
        row = turns._turns

        async def claim(group: StateGroupTransaction) -> tuple[ExecutionRecord, int]:
            tx = group.transaction(execution_store)
            current = await repository.get_in_transaction(tx, key.turn_id, tenant_id=self._tenant_id)
            if current is None or current != execution:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            # Invalidate the stale attempt CAS without fabricating an agent run
            # or treating this turn handover as model dispatch authority.
            now = await tx.now()
            renewed = await repository.compare_and_swap_in_transaction(
                tx, key.turn_id, tenant_id=self._tenant_id, expected_revision=current.revision,
                next_record=replace(current, revision=current.revision + 1, updated_at=max(current.updated_at, now)),
            )

            async def take_over(session):
                updated = await session.execute(row.update().where(
                    *predicate, occupied, row.c.state == "accepted", row.c.lease_until <= turns._now,
                ).values(generation=generation + 1, lease_until=turns._now + lease_seconds))
                if updated.rowcount != 1:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)

            await group.transaction(store).run_sql(turns._context, take_over)
            await task_repository._guard_recovering_bound_execution_in_transaction(
                group.transaction(task_repository.state_store), task_lease, recovery_operation,
                execution_id=key.turn_id,
            )
            if _native_step is not None:
                assert tools is not None
                first_run = agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                         execution_id=key.turn_id, agent_run_seq=1)
                if await _native_step.get_run_in_transaction(tx, run_id=first_run) is not None:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                existing_effects = await group.transaction(tools.state_store).list_records(RecordQuery(
                    kind="tool_operation", parent_key=tools._parent("tool_operation", "execution", (key.turn_id,)), limit=1,
                ))
                if existing_effects:
                    raise AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "turn_takeover", "reason": "existing_tool_receipt_prevents_takeover"},
                    )
            return renewed, generation + 1

        # An unknown commit cannot grant launch or a second takeover.
        return await execution_store.storage_group.mutate(stores, claim)

    def cold_step_store(
        self, execution: ExecutionRecord, turns: "SqlSessionTurns",
        native: "SqlStepStore", run_id: str, authority: "_TaskGraphCancelOwner",
    ) -> ToolRepositoryImpl:
        from ._step_store import SqlStepStore
        from ._task_repository import _TaskGraphCancelOwner

        tools = self._tools
        if (type(native) is not SqlStepStore or not isinstance(authority, _TaskGraphCancelOwner)
                or type(tools) is not ToolRepositoryImpl
                or execution.native_step_source is None or execution.native_step_source != native.backup_source
                or execution.agent_run_seq < 1
                or run_id != agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                           execution_id=execution.execution_id, agent_run_seq=execution.agent_run_seq)):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        turns._require_checkpoint_store(native)
        if not _same_group((self._execution.state_store, tools.state_store)):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        return tools

    async def require_cold_cancelled_step(
        self, group: StateGroupTransaction, execution_id: str, *, tools: ToolRepositoryImpl,
        native: "SqlStepStore", run_id: str, conversation_id: str, _write_if_missing: bool = False,
    ) -> None:
        from ..steps import NativeLifecycleEvent

        execution_tx = group.transaction(self._execution.state_store)
        key = (run_id, NativeLifecycleEvent.source_key())
        marker = (await native.read_fixed_events((key,), transaction=execution_tx)).get(key)
        unresolved = await group.transaction(tools.state_store).list_records(RecordQuery(
            kind="tool_operation", parent_key=tools._parent("tool_operation", "execution", (execution_id,)),
            states=frozenset({
                ToolOperationStatus.PENDING.value, ToolOperationStatus.CLAIMED.value,
                ToolOperationStatus.EFFECT_UNKNOWN.value,
            }), limit=1,
        ))
        if unresolved:
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={"phase": "turn_cancel", "reason": "unsettled_tool_receipt"},
            )
        if marker is None and _write_if_missing:
            await native._record_cold_cancelled_lifecycle(
                execution_tx, run_id=run_id, conversation_id=conversation_id, occurred_at=await execution_tx.now(),
            )
        elif (not isinstance(marker, NativeLifecycleEvent) or marker.outcome != "cancelled"
                or marker.conversation_id != conversation_id):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)

    async def claim_expired_linked_cancellation(
        self, expected_execution: ExecutionRecord, *, turns: "SqlSessionTurns", key: "SessionTurnKey",
        generation: int, task_repository: "TaskRepositoryImpl", task_lease: "TaskLease | _TaskGraphCancelOwner",
        lease_seconds: int,
        _cold_step: "tuple[SqlStepStore, str, str] | None" = None,
    ) -> tuple[ExecutionRecord, int]:
        """Rotate both producers of an expired Stop, without creating a new model attempt."""
        if lease_seconds < 1:
            raise ValueError("the turn lease must be positive")
        if (expected_execution.execution_id != key.turn_id
                or expected_execution.root_execution_id != key.turn_id
                or expected_execution.session_id is not None
                or expected_execution.parent_execution_id is not None
                or expected_execution.parent_invocation_id is not None
                or not expected_execution.requires_task_invocation_capture
                or expected_execution.status is not ExecutionStatus.CANCELLING):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (expected_execution.restart_checkpoints != (_cold_step is not None)
                or expected_execution.recovery_state in {ExecutionRecoveryState.HANDOFF, ExecutionRecoveryState.WAITING}
                or (expected_execution.recovery is not None and expected_execution.recovery.pending_tools is not None)):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        launch = (turns, key, generation, task_repository, task_lease)
        repository = self._execution
        execution_store = repository.state_store
        cold_tools = (None if _cold_step is None else self.cold_step_store(
            expected_execution, turns, _cold_step[0], _cold_step[1], task_lease,
        ))
        stores = _dedupe_stores((execution_store, *self.launch_stores(key.turn_id, launch),
                                 *((cold_tools.state_store,) if cold_tools is not None else ())))
        store, predicate, occupied = self.turn_owner(turns, key, generation)
        row = turns._turns
        claim_id = uuid4().hex

        async def claim(group: StateGroupTransaction) -> tuple[ExecutionRecord, int]:
            tx = group.transaction(execution_store)
            current = await repository.get_in_transaction(tx, key.turn_id, tenant_id=self._tenant_id)
            if (current is None or current != expected_execution
                    or current.producer_generation >= current.revision + 1):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            now = await tx.now()
            rotated = await repository.compare_and_swap_in_transaction(
                tx, key.turn_id, tenant_id=self._tenant_id, expected_revision=current.revision,
                next_record=replace(
                    current, revision=current.revision + 1, producer_generation=current.revision + 1,
                    producer_claim_id=claim_id, updated_at=max(current.updated_at, now),
                ),
            )

            async def take_over(session):
                updated = await session.execute(row.update().where(
                    *predicate, occupied, row.c.state == "cancelling", row.c.lease_until <= turns._now,
                ).values(generation=generation + 1, lease_until=turns._now + lease_seconds))
                if updated.rowcount != 1:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)

            await group.transaction(store).run_sql(turns._context, take_over)
            await self.guard_cold_task(group, task_repository, task_lease, execution_id=key.turn_id)
            if _cold_step is not None:
                assert cold_tools is not None
                native, run_id, conversation_id = _cold_step
                await self.require_cold_cancelled_step(
                    group, key.turn_id, tools=cold_tools, native=native, run_id=run_id,
                    conversation_id=conversation_id, _write_if_missing=True,
                )
            return rotated, generation + 1

        # Unknown commit doesn't confer a permission to settle/dispatch.
        return await execution_store.storage_group.mutate(stores, claim)

    async def observe_turn(
        self, *, turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int,
    ) -> tuple[ExecutionRecord, str] | None:
        """Read an exact grouped outcome; an unknown commit is not permission to retry."""
        from sqlalchemy import select

        store, predicate, occupied = self.turn_owner(turns, key, generation)
        repository = self._execution
        execution_store = repository.state_store
        row = turns._turns
        statement = select(row.c.state, occupied).where(*predicate)

        async def observe(group: StateGroupTransaction) -> tuple[ExecutionRecord, str] | None:
            async def turn_state(session):
                return (await session.execute(statement)).one_or_none()

            turn = await group.transaction(store).run_sql(turns._context, turn_state)
            if turn is None:
                return None
            state, active = turn
            execution = await repository.get_in_transaction(
                group.transaction(execution_store), key.turn_id, tenant_id=self._tenant_id,
            )
            compatible = {
                "accepted": {ExecutionStatus.PENDING_START, ExecutionStatus.STARTED, ExecutionStatus.FINALIZING},
                "cancelling": {ExecutionStatus.CANCELLING},
                "succeeded": {ExecutionStatus.SUCCEEDED},
                "failed": {ExecutionStatus.FAILED},
                "cancelled": {ExecutionStatus.CANCELLED},
            }
            if (
                execution is None or execution.root_execution_id != key.turn_id
                or execution.session_id is not None or not execution.requires_task_invocation_capture
                or execution.status not in compatible.get(state, ())
                or active != (state in {"accepted", "cancelling"})
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "graph_turn_execution_identity_status_or_occupancy_mismatch"},
                )
            return execution, state

        return await execution_store.storage_group.read_many(_dedupe_stores((execution_store, store)), observe)


__all__ = ["GraphTurnAuthority"]
