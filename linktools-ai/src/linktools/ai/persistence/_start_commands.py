#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable execution admission and attempt start commands."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4
from linktools.core import environ
from ..agent import AgentBindingContract
from ..core import (
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionStatus,
    IdempotencyStatus,
    OperationLedgerInput,
    Principal,
    SessionStatus,
    ToolOperationStatus,
    canonical_sha256,
    agent_run_id,
)
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload, TurnCoordination, TurnScopeIdentity
from pydantic_ai.messages import ModelRequest, UserPromptPart
from ._message_root import NativeUserInputReference
from ._archive import ContentArchive, PreparedArchive
from ..session import SessionTurnRef
from .contracts import (
    AgentAttemptClaim,
    ConversationCursor,
    EventRepository,
    ExecutionRecord,
    ExecutionRepository,
    ExecutionStartClaim,
    ExecutionStartReservation,
    ExecutionStartReservationResult,
    ExecutionStartReceipt,
    IdempotencyRecord,
    IdempotencyRepository,
    RuntimePayloadRef,
    OperationLedgerRepository,
    ExecutionRecoveryState,
    RecoveryHandoffPhase,
    SessionRecord,
    SessionRepository,
    ToolOperationRecord,
)
from .durability import (
    CommitObservation,
    DurableCommitState,
    run_durable_commit,
)
from ._execution_repository import ExecutionRepositoryImpl
from ._idempotency_repository import IdempotencyRepositoryImpl
from .turns import SourceTurnWriteFence, StateTurnCoordination, _duration, _TurnGraphReadError
from ._conversation_repositories import SessionRepositoryImpl
from ._checkpoint_repositories import ToolRepositoryImpl
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    operation_identity_matches,
    read_execution,
    same_group as _same_group,
    validate_recovery_operation,
)
from ._graph_turn_authority import GraphTurnAuthority
from .state import (
    Observed,
    GroupRecordReader,
    StateGroupTransaction,
    StateStore,
    StateTransaction,
    state_store_key,
)
from ._command_support import commit_or_raise, load_command_session

if TYPE_CHECKING:
    from ._execution_authority import ExecutionAuthority, InitialExecutionAuthority
    from ..core import JsonValue
    from ._session_turn_sql import SessionTurnKey, SqlSessionTurns
    from ._task_repository import TaskRepositoryImpl
    from ..task._graph import TaskLease
    from ._graph_turn_authority import _GraphLaunch

_logger = environ.get_logger("ai.runtime.state.commands")


class _GroupedStartUnavailable(AIError):
    """The transaction body explicitly declined this route; nothing may commit."""

    def __init__(self) -> None:
        super().__init__(ErrorCode.STORAGE_CONFLICT)


class StartStateCommands:
    """Own durable execution admission, producer claim and start reconciliation."""

    def __init__(
        self, execution: ExecutionRepository, *, namespace: str, events: EventRepository,
        operations: OperationLedgerRepository | None, conversation: SessionRepository | None,
        tools: object | None, background_tasks: "set[asyncio.Task[object]]",
        graph_authority: GraphTurnAuthority,
    ) -> None:
        self._execution = execution
        self._namespace = namespace
        self._tenant_id = execution.tenant_id
        self._events = events
        self._operations = operations
        self._conversation = conversation
        self._tools = tools
        self._background_tasks = background_tasks
        self.graph_authority = graph_authority

    @staticmethod
    async def read_session_start(
        sessions: SessionRepository, identities: IdempotencyRepository,
        session_id: str, idempotency_key: str, *, tenant_id: str,
    ) -> tuple[SessionRecord | None, IdempotencyRecord | None]:
        """Capture admission hints in one short read; reservation remains the authority."""
        stores = _dedupe_stores((sessions.state_store, identities.state_store))
        async def read(group: StateGroupTransaction | None):
            if (isinstance(group, GroupRecordReader) and isinstance(sessions, SessionRepositoryImpl)
                    and isinstance(identities, IdempotencyRepositoryImpl)):
                keys = {sessions.state_store: (sessions.session_record_key(session_id),)}
                store = identities.state_store
                keys[store] = (*keys.get(store, ()), identities._key("idempotency",
                    identities._identity_key("session.resume", idempotency_key)))
                await group.get_records(keys)
            return (await sessions.get(session_id, tenant_id=tenant_id),
                    await identities.get("session.resume", idempotency_key, tenant_id=tenant_id))
        if _same_group(stores):
            return await stores[0].storage_group.read_many(stores, read)
        return await read(None)

    @staticmethod
    async def read_pending_admission(
        identities: IdempotencyRepository, scope: str, idempotency_key: str, *,
        tenant_id: str, sessions: SessionRepository | None = None,
        session_id: str | None = None,
    ) -> tuple[IdempotencyRecord | None, SessionRecord | None]:
        """Recheck durable owners after the ephemeral claim in one fresh transaction."""
        stores = _dedupe_stores((identities.state_store,) if sessions is None
                                else (identities.state_store, sessions.state_store))

        async def read(_group: StateGroupTransaction | None):
            existing = await identities.state_store.read(
                lambda _transaction: identities.get(scope, idempotency_key, tenant_id=tenant_id)
            )
            # Replay/conflict takes precedence; do not decode a session it will not use.
            if existing is not None or sessions is None or session_id is None:
                return existing, None
            current = await sessions.state_store.read(
                lambda _transaction: sessions.get(session_id, tenant_id=tenant_id)
            )
            return None, current

        if _same_group(stores):
            return await stores[0].storage_group.read_many(stores, read)
        return await read(None)

    def can_claim_and_reserve_start(
        self, authority: StateTurnCoordination, reservation: ExecutionStartReservation, expected_session: SessionRecord,
    ) -> bool:
        return self._grouped_start_stores(authority, reservation, expected_session) is not None

    def _grouped_start_stores(
        self, authority: StateTurnCoordination, reservation: ExecutionStartReservation, expected_session: SessionRecord,
    ) -> tuple[StateStore, ...] | None:
        initial = reservation.execution
        if (type(authority) is not StateTurnCoordination or authority._coowned
                or type(self._conversation) is not SessionRepositoryImpl
                or type(self._execution) is not ExecutionRepositoryImpl
                or initial.session_id is None or initial.session_id != expected_session.session_id
                or not initial.conversation or initial.parent_execution_id is not None or initial.input_context is not None
                or initial.stored_user_input is None or initial.stored_user_input.codec != "text"
                or initial.budget_scope_id is not None or reservation.budget is not None):
            return None
        execution_store = self._execution.state_store
        session_store = self._conversation.state_store
        stores = _dedupe_stores((authority._store, execution_store, session_store,
                                self._execution._idempotency.state_store, self._events.state_store))
        return stores if _same_group(stores) else None

    async def claim_and_reserve_start(
        self, authority: StateTurnCoordination, scope: TurnScopeIdentity, reservation: ExecutionStartReservation, *,
        expected_session: SessionRecord, session_key: str, request_key: str, owner_id: str, lease_seconds: float,
    ) -> tuple[TurnCoordination | None, ExecutionStartReservationResult | None] | None:
        """Return coordinated local admission or a rollback-proven unsupported route.

        The original coordination and reservation APIs remain the paths for split
        storage and deferred publication. Only this command owns the combined
        commit and its readback.
        """
        initial, identity = reservation.execution, reservation.idempotency
        stores = self._grouped_start_stores(authority, reservation, expected_session)
        if stores is None:
            return None
        execution_store = self._execution.state_store
        session_store = self._conversation.state_store
        authority._writable()
        local_scope = authority._local_scope(scope)
        sql_coordination = authority._sql_source(local_scope)
        if (session_key != f"session:{initial.session_id}"
                or request_key != canonical_sha256([identity.scope, identity.idempotency_key])):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        duration = _duration(lease_seconds)
        token = uuid4().hex
        await self._execution.prepare_content(initial)
        claim = ExecutionStartClaim(initial.execution_id, initial.revision, initial.event_seq,
                                    identity.scope, identity.idempotency_key, identity.request_digest,
                                    initial.created_at)

        async def find_receipt() -> ExecutionStartReservationResult | None:
            existing = await self._execution.get_start_idempotency(claim)
            if existing is None:
                return None
            if (existing.request_digest != identity.request_digest
                    or existing.resource_kind is not identity.resource_kind):
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            record = await self._execution.get(existing.resource_id, tenant_id=self._tenant_id)
            if (record is None or record.session_id != initial.session_id
                    or record.parent_execution_id is not None):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "start_receipt_execution_missing_or_wrong_session"},
                )
            return ExecutionStartReservationResult(record, existing, False)

        async def mutate(group: StateGroupTransaction) -> tuple[TurnCoordination | None, ExecutionStartReservationResult | None]:
            execution_tx = group.transaction(execution_store)
            session_tx = group.transaction(session_store)
            authority_tx = group.transaction(authority._store)
            if isinstance(group, GroupRecordReader):
                keys: dict[StateStore, tuple[bytes, ...]] = {}
                coordinates = () if sql_coordination is not None else (
                    (authority._store, authority._records.key(local_scope, "turn_session", session_key)),
                    (authority._store, authority._records.key(local_scope, "turn_request", request_key)),
                    (authority._store, authority._records.key(local_scope, "turn_execution", initial.execution_id)),
                )
                for store, key in (
                    (execution_store, self._execution.execution_record_key(initial.execution_id)),
                    (self._execution._idempotency.state_store, self._execution.start_idempotency_record_key(identity)),
                    (session_store, self._conversation.session_record_key(initial.session_id)),
                    *coordinates,
                ):
                    keys[store] = (*keys.get(store, ()), key)
                try:
                    await group.get_records(keys)
                except AIError as error:
                    if error.code is not ErrorCode.STORAGE_INTEGRITY_ERROR:
                        raise
                    # Preserve receipt priority if a companion failed eager decoding.
            session = await self._conversation.get_in_transaction(session_tx, initial.session_id, tenant_id=self._tenant_id)
            if session is None:
                raise AIError(ErrorCode.SESSION_NOT_FOUND)
            _require_session_capture(session, expected_session)
            if session.status is not SessionStatus.OPEN:
                raise AIError(ErrorCode.SESSION_CONFLICT)
            replay = await find_receipt()
            if replay is not None:
                if (replay.idempotency.status is IdempotencyStatus.START_UNKNOWN
                        or replay.execution.status is ExecutionStatus.START_UNKNOWN):
                    raise AIError(
                        ErrorCode.EXECUTION_START_UNKNOWN,
                        safe_details={"phase": "turn_admission", "reason": "receipt_reports_start_unknown"},
                    )
                if (replay.idempotency.status is IdempotencyStatus.RESERVED
                        or (replay.execution.status is ExecutionStatus.STARTED and replay.execution.agent_run_seq == 0)):
                    # Original replay/launch owns these incomplete start paths.
                    raise _GroupedStartUnavailable()
                else:
                    return None, replay
            if session.continuation != expected_session.continuation:
                raise AIError(ErrorCode.SESSION_BUSY)
            if session.history_quality == "unavailable":
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            stale = None
            if session.active_execution_id is not None:
                stale = await self._execution.get_in_transaction(execution_tx, session.active_execution_id, tenant_id=self._tenant_id)
                if (stale is None or stale.session_id != initial.session_id
                        or stale.parent_execution_id is not None):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "stale_start_receipt_execution_missing_or_wrong_session"},
                    )
                if stale.status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
                    # Leave guarded recovery/old actor replay to its established entry point.
                    raise AIError(ErrorCode.SESSION_BUSY)
            async def reserve() -> ExecutionStartReservationResult:
                if stale is not None:
                    await self._conversation.release_execution_in_transaction(
                        session_tx, initial.session_id, tenant_id=self._tenant_id, execution_id=stale.execution_id,
                        history_unavailable=stale.invalidates_session_history, require_turn_commit=stale.conversation,
                    )
                result = await self._reserve_start_in_transaction(
                    group, reservation, claim, expected_cursor=expected_session.continuation,
                    expected_session=expected_session,
                )
                if result is None:
                    raise _GroupedStartUnavailable()
                if not result.created or result.execution.execution_id != initial.execution_id:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                return result

            coordinated = await authority._claim_in_transaction(
                authority_tx, local_scope, session_key=session_key, request_key=request_key,
                request_digest=identity.request_digest, execution_id=initial.execution_id,
                duration=duration, owner_id=owner_id, token=token,
            )
            if coordinated is None:
                raise AIError(ErrorCode.SESSION_BUSY)
            if coordinated.lease is None:
                return coordinated, None
            return coordinated, await reserve()

        async def readback(group: StateGroupTransaction) -> tuple[TurnCoordination | None, ExecutionStartReservationResult | None] | None:
            replay = await find_receipt()
            if replay is None or replay.execution.execution_id != initial.execution_id:
                return None
            graph = None
            if sql_coordination is not None:
                coordinated = await authority._confirmed(
                    local_scope, initial.execution_id, receipt=token, kind="claim",
                    expected_claim=(session_key, request_key, identity.request_digest, owner_id),
                )
                if not isinstance(coordinated, TurnCoordination) or coordinated.lease is None:
                    return None
            else:
                graph = await authority._anchor(group.transaction(authority._store), local_scope, "turn_execution", initial.execution_id)
                if (graph is None or graph.execution.data["token"] != token
                        or graph.execution.data["owner_id"] != owner_id
                        or graph.execution.data["request_key"] != request_key
                        or graph.execution.data["request_digest"] != identity.request_digest
                        or graph.execution.data["session_key"] != session_key):
                    return None
                coordinated = authority._coordination(graph, owned=True)
            session = await self._conversation.get_in_transaction(
                group.transaction(session_store), initial.session_id, tenant_id=self._tenant_id,
            )
            if (session is None or session.active_execution_id != initial.execution_id
                    or session.continuation != expected_session.continuation
                    or replay.idempotency.status is not IdempotencyStatus.STARTED
                    or replay.execution.status is not ExecutionStatus.STARTED
                    or replay.execution.agent_run_seq != 0
                    or graph is not None and graph.session.lease_expires_at <= await group.transaction(authority._store).now()):
                return None
            reconciled = await self._reconcile_start_unknown(
                claim, session_id=initial.session_id, expected_cursor=expected_session.continuation,
                expected_session=expected_session,
            )
            if reconciled != replay.execution:
                return None
            return coordinated, replace(replay, session=session, created=True)

        for attempt in range(3):
            try:
                return await execution_store.storage_group.mutate(stores, mutate)
            except _GroupedStartUnavailable:
                return None
            except _TurnGraphReadError as error:
                if not await authority._anchor_advanced(error):
                    raise
                if attempt == 2:
                    raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            except AIError as error:
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    try:
                        confirmed = await execution_store.storage_group.read_many(stores, readback)
                    except Exception as read_error:
                        raise error from read_error
                    if confirmed is not None:
                        return confirmed
                    raise
                if error.code is not ErrorCode.STORAGE_CONFLICT or attempt == 2:
                    raise
            await asyncio.sleep(0)
        raise AssertionError("unreachable grouped admission attempt")

    async def _prepare_fresh_canonical_graph_start(
        self, reservation: ExecutionStartReservation, *, task_repository: "TaskRepositoryImpl", task_lease: "TaskLease",
    ) -> bool:
        """Check the original identity and lease before evaluating optional pure input preparation."""
        execution = reservation.execution
        identity = reservation.idempotency
        claim = ExecutionStartClaim(
            execution.execution_id, execution.revision, execution.event_seq,
            identity.scope, identity.idempotency_key, identity.request_digest, execution.created_at,
        )

        async def replay_exists() -> bool:
            existing = await self._execution.get_start_idempotency(claim)
            if existing is None:
                return False
            if existing.request_digest != identity.request_digest:
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            return True

        if await replay_exists():
            return False
        try:
            await task_repository.lease_commands.require_unbound_task_lease(task_lease)
        except AIError as error:
            # Another contender may have committed and moved the lease after the
            # identity read. Reuse its receipt, never evaluate a second projection.
            if error.code in {ErrorCode.TASK_FENCE_STALE, ErrorCode.TASK_RESULT_CONFLICT} and await replay_exists():
                return False
            raise
        return True

    async def _reserve_canonical_graph_start(
        self, reservation: ExecutionStartReservation, *, turns: "SqlSessionTurns", key: "SessionTurnKey",
        expected_revision: int, context_from: int, context_through: int,
        request_key: str, request: "dict[str, JsonValue]", lease_seconds: int,
        task_repository: "TaskRepositoryImpl", task_lease: "TaskLease",
        instruction_scopes: tuple[str, ...] | None = None,
    ) -> ExecutionStartReservationResult:
        """Reserve the root Graph owner and its exact canonical turn in one group."""
        from ._task_repository import TaskRepositoryImpl

        repository = self._execution
        execution = reservation.execution
        binding = execution.binding
        if (
            type(repository) is not ExecutionRepositoryImpl
            or type(task_repository) is not TaskRepositoryImpl or task_lease.tenant_id != self._tenant_id
            or turns._scope != state_store_key(self._namespace, self._tenant_id, "regenerable-session")
            or execution.execution_id != key.turn_id or execution.root_execution_id != key.turn_id
            or execution.session_id is not None or execution.parent_execution_id is not None
            or execution.parent_invocation_id is not None or not execution.requires_task_invocation_capture
            or not isinstance(binding, AgentBindingContract)
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if execution.input_context is not None or execution.context_imported or "input" in request:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        from ..model import native_graph_input_content, native_graph_input_metadata

        prompt = native_graph_input_content(execution.stored_user_input)
        if (
            prompt is None or request.get("prompt") != (prompt if isinstance(prompt, str) else "")
            or request.get("principal") != {
                "principal_id": execution.principal_id, "tenant_id": self._tenant_id,
                "kind": execution.principal_kind,
            }
            or "graph_execution" in request
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        transcript_store = turns._transcript_write_binding
        if transcript_store is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "runtime_state_commands", "reason": "session_transcript_write_binding_missing"},
            )
        store, archive_provider, native = transcript_store
        if not _same_group((repository.state_store, store, task_repository.state_store)):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        archive = await archive_provider(create=True)
        if not _same_group((store, archive.store)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        metadata = native_graph_input_metadata(execution.stored_user_input)
        if metadata is not None and not archive.supports_attachment_objects:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        prepared = PreparedArchive()
        source = NativeUserInputReference(await native.prepare_archived_messages(
            (ModelRequest(
                parts=[UserPromptPart(content=prompt, timestamp=execution.created_at)],
                metadata=metadata,
            ),), prepared,
        ), 0)
        admission = await turns._prepare_accept(
            key, expected_revision=expected_revision, context_from=context_from, context_through=context_through,
            request_key=request_key, request={
                **request, "graph_execution": execution.execution_id, "prompt": "", "input": source.to_json(),
            },
            binding=binding.to_payload(), lease_seconds=lease_seconds, budget=None, instruction_scopes=instruction_scopes,
        )
        stores = tuple(dict.fromkeys((repository.state_store, archive.store, task_repository.state_store, *admission.stores)))

        async def mutate(group: StateGroupTransaction) -> ExecutionStartReservationResult:
            from ._native_content_index import stage_owner
            from ._session_transcript import SESSION_TURN_TABLE

            reserved = await repository.reserve_started(reservation, _admitted_input_source=source)
            if not reserved.created:
                return reserved
            if not await turns._accept_in_group(group, admission):
                raise AIError(ErrorCode.SESSION_CONFLICT)
            await task_repository.bind_execution(
                task_lease, tenant_id=self._tenant_id, execution_id=key.turn_id,
            )
            values = turns._turn_values(key)

            async def stage(session) -> None:
                stage_owner(session, SESSION_TURN_TABLE, turns._scope,
                            (values["session_key"], values["turn_id"]), source.root)

            await group.transaction(store).run_sql(turns._context, stage)
            await archive.publish(group.transaction(archive.store), prepared)
            return reserved

        # An unknown commit is deliberately not retried or promoted into a claim.
        result = await stores[0].storage_group.mutate(stores, mutate)
        if result.created:
            turns._note_accepted(admission)
        return result

    async def reserve_start_checkpoint(
        self, reservation: ExecutionStartReservation, *,
        expected_cursor: ConversationCursor | None,
        expected_session: SessionRecord | None = None,
        authority: "ExecutionAuthority | None" = None,
    ) -> ExecutionStartReservationResult | None:
        """Reserve and admit a new local execution without publishing a worker."""
        initial = reservation.execution
        if (type(self._execution) is not ExecutionRepositoryImpl
                or initial.parent_execution_id is not None):
            return None
        stores = [self._execution.state_store]
        if initial.session_id is not None:
            if self._conversation is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            if type(self._conversation) is not SessionRepositoryImpl:
                return None
            stores.append(self._conversation.state_store)
        if not _same_group(stores):
            return None
        await self._execution.prepare_content(initial)
        identity = reservation.idempotency
        claim = ExecutionStartClaim(initial.execution_id, initial.revision, initial.event_seq,
                                    identity.scope, identity.idempotency_key,
                                    identity.request_digest, initial.created_at)

        async def mutate(group: StateGroupTransaction) -> ExecutionStartReservationResult | None:
            return await self._reserve_start_in_transaction(
                group, reservation, claim, expected_cursor=expected_cursor, expected_session=expected_session,
                authority=authority,
            )

        for attempt in range(2):
            try:
                return await stores[0].storage_group.mutate(stores, mutate)
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise
                observed_identity = await self._execution.get_start_idempotency(claim)
                own = await self._execution.get(initial.execution_id, tenant_id=self._tenant_id)
                if observed_identity is None:
                    if own is not None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "unexpected_existing_start_identity"},
                        ) from error
                    if attempt == 0:
                        continue
                    raise
                if (observed_identity.request_digest != identity.request_digest
                        or observed_identity.resource_kind != identity.resource_kind):
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT) from error
                if observed_identity.resource_id != initial.execution_id:
                    winner = await self._execution.get(observed_identity.resource_id, tenant_id=self._tenant_id)
                    if winner is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "start_reservation_conflict_winner_missing"},
                        ) from error
                    return ExecutionStartReservationResult(winner, observed_identity, False)
                started = await self._reconcile_start_unknown(
                    claim, session_id=initial.session_id,
                    expected_cursor=expected_cursor, expected_session=expected_session,
                )
                if started is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "start_record_missing_after_acceptance"},
                    ) from error
                session = (None if initial.session_id is None else
                       await load_command_session(self._conversation, initial.session_id, tenant_id=self._tenant_id))
                if initial.session_id is not None and (session is None or session.active_execution_id != initial.execution_id):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "session_did_not_retain_execution_occupancy"},
                    ) from error
                return ExecutionStartReservationResult(started, observed_identity, True, session=session)
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "start_checkpoint_reservation"})

    async def _reserve_start_in_transaction(
        self, group: StateGroupTransaction, reservation: ExecutionStartReservation, claim: ExecutionStartClaim, *,
        expected_cursor: ConversationCursor | None, expected_session: SessionRecord | None,
        authority: "ExecutionAuthority | InitialExecutionAuthority | None" = None,
    ) -> ExecutionStartReservationResult | None:
        initial, identity = reservation.execution, reservation.idempotency
        if initial.session_id is not None and isinstance(group, GroupRecordReader):
            keys = {self._execution.state_store: (
                self._execution.execution_record_key(initial.execution_id),
                self._execution.start_idempotency_record_key(identity),
            )}
            store = self._conversation.state_store
            keys[store] = (*keys.get(store, ()), self._conversation.session_record_key(initial.session_id))
            await group.get_records(keys)
        # Busy, stale-owner and changed-cursor admissions retain the existing
        # reservation/rejection path, including durable failed request keys.
        if initial.session_id is not None:
            session = await self._conversation.get_in_transaction(
                group.transaction(self._conversation.state_store), initial.session_id,
                tenant_id=self._tenant_id,
            )
            if session is not None and expected_session is not None:
                _require_session_capture(session, expected_session)
            if (session is None or session.status is not SessionStatus.OPEN
                    or session.active_execution_id is not None
                    or session.continuation != expected_cursor
                    or session.history_quality == "unavailable"):
                return None
        reserved = await self._execution.reserve_started(reservation, authority=authority)
        if not reserved.created:
            return reserved
        turns: list[SessionTurnRef] = []
        started = reserved.execution
        if initial.session_id is not None:
            await self._conversation.admit_execution_in_transaction(
                group.transaction(self._conversation.state_store), initial.session_id,
                tenant_id=self._tenant_id, execution_id=claim.execution_id,
                expected=expected_cursor, expected_session=expected_session,
                admitted_turn=turns.append,
            )
        started_identity = await self._execution.get_start_idempotency(claim)
        if started_identity is None or started_identity.status is not IdempotencyStatus.STARTED:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "start_idempotency_receipt_missing_or_not_started"},
            )
        admitted_session = (None if initial.session_id is None else
            await self._conversation.get_in_transaction(
                group.transaction(self._conversation.state_store), initial.session_id,
                tenant_id=self._tenant_id,
            ))
        observed = await self._execution.get_observed_in_transaction(
            group.transaction(self._execution.state_store), initial.execution_id, tenant_id=self._tenant_id,
        )
        if observed is None or observed.value != started:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "started_execution_readback_differs"},
            )
        return ExecutionStartReceipt(
            started, started_identity, True, session=admitted_session,
            observed=observed, turn=turns[0] if turns else None,
        )

    async def commit_start_checkpoint(
        self,
        claim: ExecutionStartClaim,
        *,
        session_id: str | None = None,
        expected_cursor: ConversationCursor | None = None,
        expected_session: SessionRecord | None = None,
        admitted_turn: Callable[[SessionTurnRef], None] | None = None,
    ) -> ExecutionRecord:
        _logger.debug(
            "start checkpoint requested: execution=%s session=%s",
            claim.execution_id,
            session_id,
        )
        stores = [self._execution.state_store]
        if session_id is not None:
            if self._conversation is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            stores.append(self._conversation.state_store)
        if _same_group(stores):
            async def callback(group: StateGroupTransaction) -> ExecutionRecord:
                transaction = group.transaction(self._execution.state_store)
                if session_id is not None:
                    session_transaction = group.transaction(self._conversation.state_store)
                    session = await self._conversation.get_in_transaction(
                        session_transaction,
                        session_id,
                        tenant_id=self._tenant_id,
                    )
                    if session is not None and expected_session is not None:
                        _require_session_capture(session, expected_session)
                    if session is None:
                        raise AIError(ErrorCode.STORAGE_NOT_FOUND)
                    if session.active_execution_id not in {None, claim.execution_id}:
                        owner = await self._execution.get_in_transaction(
                            transaction,
                            session.active_execution_id,
                            tenant_id=self._tenant_id,
                        )
                        if (
                            owner is None
                            or owner.session_id != session_id
                            or owner.parent_execution_id is not None
                        ):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "session_occupant_execution_missing_or_wrong_owner"},
                            )
                        if owner.status not in {
                            ExecutionStatus.SUCCEEDED,
                            ExecutionStatus.FAILED,
                            ExecutionStatus.CANCELLED,
                        }:
                            if session.status is not SessionStatus.OPEN:
                                raise AIError(ErrorCode.SESSION_CONFLICT)
                            raise AIError(ErrorCode.SESSION_BUSY)
                        await self._conversation.release_execution_in_transaction(
                            session_transaction,
                            session_id,
                            tenant_id=self._tenant_id,
                            execution_id=owner.execution_id,
                            history_unavailable=owner.invalidates_session_history,
                            require_turn_commit=owner.conversation,
                        )
                    await self._conversation.admit_execution_in_transaction(
                        session_transaction,
                        session_id,
                        tenant_id=self._tenant_id,
                        execution_id=claim.execution_id,
                        expected=expected_cursor,
                        expected_session=expected_session,
                        **({"admitted_turn": admitted_turn} if type(self._conversation) is SessionRepositoryImpl else {}),
                    )
                return await self._execution.claim_start_in_transaction(transaction, claim)

            try:
                return await stores[0].storage_group.mutate(stores, callback)
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise
                observed = await self._reconcile_start_unknown(
                    claim,
                    session_id=session_id,
                    expected_cursor=expected_cursor, expected_session=expected_session,
                )
                if observed is not None:
                    return observed
                return await stores[0].storage_group.mutate(stores, callback)
        if session_id is not None:
            for attempt in range(2):
                try:
                    await self._admit_split_start(
                        session_id,
                        tenant_id=self._tenant_id,
                        execution_id=claim.execution_id,
                        expected=expected_cursor,
                        expected_session=expected_session,
                    )
                    break
                except AIError as error:
                    if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or attempt == 1:
                        raise
                    session = await load_command_session(self._conversation,
                        session_id,
                        tenant_id=self._tenant_id,
                    )
                    if (
                        session is not None
                        and session.active_execution_id == claim.execution_id
                        and session.continuation == expected_cursor
                    ):
                        break
        return await self._execution.claim_start(claim)

    async def commit_agent_attempt_checkpoint(
        self,
        claim: AgentAttemptClaim,
        *,
        recovery_operation: OperationLedgerInput | None = None,
        source_agent_run_id: str | None = None,
        completed_tool_call_ids: frozenset[str] = frozenset(),
        turn_fence: SourceTurnWriteFence | None = None,
        _graph_launch: "_GraphLaunch | None" = None,
    ) -> Observed[ExecutionRecord]:
        return await self._commit_agent_attempt_checkpoint(
            claim, recovery_operation=recovery_operation, source_agent_run_id=source_agent_run_id,
            completed_tool_call_ids=completed_tool_call_ids, turn_fence=turn_fence, _graph_launch=_graph_launch,
        )

    async def commit_prepared_agent_attempt_checkpoint(
        self, claim: AgentAttemptClaim, input_context: RuntimePayloadRef, *,
        context_write: tuple[ContentArchive, PreparedArchive] | None = None,
        observed: Observed[ExecutionRecord] | None = None,
        turn_fence: SourceTurnWriteFence | None = None,
        _graph_launch: "_GraphLaunch | None" = None,
    ) -> Observed[ExecutionRecord]:
        return await self._commit_agent_attempt_checkpoint(
            claim, prepared_input_context=input_context, context_write=context_write, observed=observed,
            turn_fence=turn_fence, _graph_launch=_graph_launch,
        )

    async def _commit_agent_attempt_checkpoint(
        self, claim: AgentAttemptClaim, *,
        recovery_operation: OperationLedgerInput | None = None,
        source_agent_run_id: str | None = None,
        completed_tool_call_ids: frozenset[str] = frozenset(),
        prepared_input_context: RuntimePayloadRef | None = None,
        context_write: tuple[ContentArchive, PreparedArchive] | None = None,
        observed: Observed[ExecutionRecord] | None = None,
        producer_claim_id: str | None = None,
        turn_fence: SourceTurnWriteFence | None = None,
        _graph_launch: "_GraphLaunch | None" = None,
    ) -> Observed[ExecutionRecord]:
        """Atomically publish the execution sequence and active recovery run."""
        stores = [self._execution.state_store]
        if turn_fence is not None:
            stores.append(turn_fence.store)
        if _graph_launch is not None:
            if turn_fence is not None or recovery_operation is not None:
                raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
            stores.extend(self.graph_authority.launch_stores(claim.execution_id, _graph_launch))
        operations = self._operations
        if recovery_operation is not None:
            if operations is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            stores.append(operations.state_store)
        stores = list(_dedupe_stores(stores))
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        next_sequence = claim.expected_agent_run_seq + 1
        producer_claim_id = producer_claim_id or (
            recovery_operation.result_ref if recovery_operation is not None else uuid4().hex
        )
        producer_generation = claim.expected_execution_revision + 1
        next_agent_run_id = agent_run_id(
            namespace=self._namespace,
            tenant_id=self._tenant_id,
            execution_id=claim.execution_id,
            agent_run_seq=next_sequence,
        )

        async def callback(
            group: StateGroupTransaction,
        ) -> Observed[ExecutionRecord]:
            if turn_fence is not None:
                await turn_fence.guard(claim.execution_id)
            execution_transaction = group.transaction(self._execution.state_store)
            existing_operation = None
            if recovery_operation is not None:
                if operations is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                existing_operation = await operations.get_in_transaction(
                    group.transaction(operations.state_store),
                    recovery_operation.operation_id, tenant_id=self._tenant_id,
                )
                if existing_operation is not None:
                    if (
                        existing_operation.execution_id != claim.execution_id
                        or not operation_identity_matches(existing_operation, recovery_operation)
                    ):
                        raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                else:
                    validate_recovery_operation(
                        recovery_operation, execution_id=claim.execution_id,
                        tenant_id=self._tenant_id, producer=True,
                    )
            current_observed = observed
            if (current_observed is None or recovery_operation is not None
                    or current_observed.value.execution_id != claim.execution_id
                    or current_observed.value.revision != claim.expected_execution_revision
                    or current_observed.value.agent_run_seq != claim.expected_agent_run_seq
                    or type(self._execution) is not ExecutionRepositoryImpl):
                current_observed = await self._execution.get_observed_in_transaction(
                    execution_transaction, claim.execution_id, tenant_id=self._tenant_id,
                )
            if current_observed is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            current_execution = current_observed.value
            current_recovery = current_execution
            if current_recovery.recovery is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if existing_operation is not None:
                return current_observed
            if (
                current_execution.revision != claim.expected_execution_revision
                or current_execution.agent_run_seq
                != claim.expected_agent_run_seq
                or current_recovery.recovery_state is not claim.expected_recovery_state
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if current_recovery.recovery_state not in {
                ExecutionRecoveryState.ADMITTED, ExecutionRecoveryState.ACTIVE,
            }:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if current_execution.status not in (
                {ExecutionStatus.STARTED, ExecutionStatus.RECOVERY_REQUIRED}
                if current_recovery.recovery_state is ExecutionRecoveryState.ACTIVE
                else {ExecutionStatus.STARTED}
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if source_agent_run_id not in {
                current_recovery.recovery.agent_run_id, current_recovery.recovery.source_agent_run_id,
            }:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if context_write is not None:
                content_archive, archive_records = context_write
                await content_archive.store.mutate(lambda tx: content_archive.publish(tx, archive_records))
            pending_tools = current_recovery.recovery.pending_tools
            if pending_tools is not None:
                approvals = tuple(call for call in pending_tools.approvals
                                  if call.tool_call_id not in completed_tool_call_ids)
                calls = tuple(call for call in pending_tools.calls
                              if call.tool_call_id not in completed_tool_call_ids)
                pending_tools = (replace(pending_tools, approvals=approvals, calls=calls)
                                 if approvals or calls else None)
            updated_recovery = replace(
                current_recovery.recovery,
                agent_run_id=next_agent_run_id,
                source_agent_run_id=source_agent_run_id,
                pending_tools=pending_tools,
            )
            confirmed = None
            if current_recovery.recovery_state is ExecutionRecoveryState.ACTIVE:
                updated_execution = await self._execution.transition_recovery_in_transaction(
                    execution_transaction, current_execution,
                    next_status=ExecutionStatus.STARTED,
                    event_type=ExecutionEventType.EXECUTION_RESUMED,
                    event_payload={"producer_claim_id": producer_claim_id},
                    next_error_code=None, next_safe_error_details={},
                    agent_run_seq=next_sequence,
                    recovery=updated_recovery,
                )
            elif prepared_input_context is not None:
                if type(self._execution) is not ExecutionRepositoryImpl:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                confirmed = await self._execution.claim_prepared_agent_run_in_transaction(
                    execution_transaction, claim.execution_id, tenant_id=self._tenant_id,
                    expected_revision=claim.expected_execution_revision,
                    expected_agent_run_seq=claim.expected_agent_run_seq,
                    input_context=prepared_input_context, producer_claim_id=producer_claim_id,
                    recovery=updated_recovery, observed=current_observed,
                )
                updated_execution = confirmed.value
            else:
                updated_execution = await self._execution.claim_next_agent_run_in_transaction(
                    execution_transaction,
                    claim.execution_id,
                    tenant_id=self._tenant_id,
                    expected_revision=claim.expected_execution_revision,
                    expected_agent_run_seq=claim.expected_agent_run_seq,
                    producer_claim_id=producer_claim_id,
                    recovery=updated_recovery,
                )
            if recovery_operation is not None:
                if operations is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                await operations.append_in_transaction(
                    group.transaction(operations.state_store), recovery_operation,
                )
            if confirmed is None:
                confirmed = await self._execution.get_observed_in_transaction(
                    execution_transaction, claim.execution_id, tenant_id=self._tenant_id,
                )
            if confirmed is None or confirmed.value != updated_execution:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "updated_agent_attempt_readback_differs"},
                )
            if _graph_launch is not None:
                # Match Graph admission's lock order: Execution -> Session -> Task.
                await self.graph_authority.guard_launch(group, claim.execution_id, _graph_launch)
            return confirmed

        if recovery_operation is not None:
            async def readback() -> CommitObservation[Observed[ExecutionRecord]]:
                if operations is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                existing = await operations.get(
                    recovery_operation.operation_id, tenant_id=self._tenant_id,
                )
                if existing is None:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if (
                    existing.execution_id != claim.execution_id
                    or not operation_identity_matches(existing, recovery_operation)
                ):
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.IDEMPOTENCY_CONFLICT),
                    )
                current_observed = await self._execution.get_observed(
                    claim.execution_id, tenant_id=self._tenant_id,
                )
                if current_observed is None:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "agent_attempt_readback_execution_missing"},
                        ),
                    )
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=current_observed,
                )

            outcome = await run_durable_commit(
                lambda: stores[0].storage_group.mutate(stores, callback),
                readback,
                background_tasks=self._background_tasks,
            )
            if outcome.state is DurableCommitState.COMMITTED:
                if outcome.value is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "confirmed_agent_attempt_receipt_missing"},
                    )
                if outcome.cancelled:
                    raise asyncio.CancelledError
                return outcome.value
            if outcome.state is DurableCommitState.NOT_COMMITTED:
                if outcome.error is not None:
                    raise outcome.error
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if outcome.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "agent_attempt_checkpoint_partially_visible"},
                ) from outcome.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "agent_attempt_checkpoint_commit"}) from outcome.error

        _logger.debug(
            "agent attempt checkpoint requested: execution=%s sequence=%s",
            claim.execution_id,
            next_sequence,
        )
        try:
            return await stores[0].storage_group.mutate(stores, callback)
        except AIError as error:
            if _graph_launch is not None:
                # An unconfirmed grouped producer claim is not dispatch authority.
                raise
            if error.code is ErrorCode.STORAGE_CONFLICT and observed is not None:
                return await self._commit_agent_attempt_checkpoint(
                    claim, prepared_input_context=prepared_input_context, context_write=context_write,
                    producer_claim_id=producer_claim_id, turn_fence=turn_fence,
                )
            if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise
            observed = await self._execution.get_observed(
                claim.execution_id,
                tenant_id=self._tenant_id,
            )
            execution = None if observed is None else observed.value
            recovery = execution
            own_claim = (
                execution is not None
                and execution.producer_generation == producer_generation
                and execution.producer_claim_id == producer_claim_id
            )
            execution_target = (
                execution is not None
                and execution.revision >= claim.expected_execution_revision + (2 if prepared_input_context is not None else 1)
                and (prepared_input_context is None or execution.input_context == prepared_input_context)
                and execution.agent_run_seq == next_sequence
            )
            recovery_target = (
                recovery is not None
                and recovery.recovery is not None
                and recovery.recovery_state is ExecutionRecoveryState.ACTIVE
                and recovery.recovery.agent_run_id == next_agent_run_id
                and recovery.recovery.source_agent_run_id == source_agent_run_id
            )
            execution_predecessor = (
                execution is not None
                and execution.revision == claim.expected_execution_revision
                and execution.agent_run_seq == claim.expected_agent_run_seq
            )
            recovery_predecessor = (
                recovery is not None
                and recovery.recovery is not None
                and recovery.recovery_state is claim.expected_recovery_state
            )
            if own_claim and execution_target and recovery_target:
                _logger.warning(
                    "agent attempt commit outcome reconciled: execution=%s sequence=%s",
                    claim.execution_id,
                    next_sequence,
                )
                return observed
            if not (execution_predecessor and recovery_predecessor):
                if not own_claim:
                    raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False) from error
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "agent_attempt_checkpoint_predecessors_do_not_match"},
                ) from error
            return await stores[0].storage_group.mutate(stores, callback)

    async def commit_native_subagent_start(
        self, claim: ExecutionStartClaim, *, turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int,
        tools: ToolRepositoryImpl, operation_id: str, owner: str, fence: int, invocation_id: str, tool_name: str,
        principal: Principal,
    ) -> ExecutionRecord:
        """Fence the child start CAS with the same native owner that reserved it."""
        if (tools is not self._tools or claim.scope != "execution.subagent"
                or claim.idempotency_key != canonical_sha256({
                    "kind": "subagent", "parent_execution_id": key.turn_id, "invocation_id": invocation_id,
                })):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        repository = self._execution

        async def start(transaction: StateTransaction) -> ExecutionRecord:
            child = await repository.claim_start_in_transaction(transaction, claim)
            if (child.lineage_kind is not ExecutionLineageKind.SUBAGENT or child.session_id is not None
                    or (child.parent_execution_id, child.root_execution_id, child.parent_invocation_id,
                        child.principal_id, child.principal_kind)
                    != (key.turn_id, key.turn_id, invocation_id, principal.principal_id, principal.kind)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            return child

        return await turns.with_claimed_subagent_parent(
            key, generation=generation, tools=tools, operation_id=operation_id, owner=owner, fence=fence,
            invocation_id=invocation_id, tool_name=tool_name, child_store=repository.state_store, principal=principal, write=start,
        )

    async def commit_recovered_native_subagent_start(
        self, turns: "SqlSessionTurns", key: "SessionTurnKey", *, generation: int, principal: Principal,
        original: ToolOperationRecord, claim: ExecutionStartClaim, tool_name: str,
    ) -> ExecutionRecord:
        """First-start an existing child only under its successor's retained exact claim."""
        tools = self._tools
        repository = self._execution
        store = turns.transcript_state_store
        if type(tools) is not ToolRepositoryImpl or type(repository) is not ExecutionRepositoryImpl or store is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "runtime_state_commands", "reason": "tool_or_execution_repository_or_transcript_store_missing"},
            )
        if (principal.tenant_id != self._tenant_id or original.execution_id != key.turn_id
                or original.agent_run_id != key.turn_id or original.tool_name != tool_name
                or original.replay_safe or original.owner is None or original.fence < 1
                or original.status not in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}
                or original.producer_generation is None or original.producer_generation >= generation
                or claim.scope != "execution.subagent" or claim.idempotency_key != canonical_sha256({
                    "kind": "subagent", "parent_execution_id": key.turn_id, "invocation_id": original.tool_call_id,
                })):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        members = _dedupe_stores((store, tools.state_store, repository.state_store))
        if not _same_group(members):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)

        async def start(group: StateGroupTransaction) -> ExecutionRecord:
            await turns.guard_step_in_transaction(
                group.transaction(store), key, generation=generation, principal=principal, _ordinary_only=True,
            )
            await tools.guard_recovered_subagent_start_in_transaction(group.transaction(tools.state_store), original)
            return await repository.claim_existing_native_subagent_in_transaction(
                group.transaction(repository.state_store), claim, parent_id=key.turn_id,
                invocation_id=original.tool_call_id, principal=principal,
            )

        # Unlike generic recovery, every exception (including an unknown ACK)
        # leaves the caller without launch authority. Never issue a second CAS.
        return await store.storage_group.mutate(members, start)

    async def settle_native_subagent_result(
        self, turns: "SqlSessionTurns", key: "SessionTurnKey", *, generation: int, principal: Principal,
        original: ToolOperationRecord, child: ExecutionRecord, result_payload: StoredPayload | None,
        error_code: str | None, error_payload: StoredPayload | None, tool_name: str,
    ) -> ToolOperationRecord:
        """Settle the original native tool receipt from exact durable child evidence."""
        tools = self._tools
        execution_store = self._execution.state_store
        store = turns.transcript_state_store
        if tools is None or store is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if (principal.tenant_id != self._tenant_id or original.execution_id != key.turn_id
                or original.agent_run_id != key.turn_id or original.tool_name != tool_name
                or original.status not in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}
                or original.owner is None or original.producer_generation is None
                or original.producer_generation >= generation):
            raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)
        members = _dedupe_stores((store, tools.state_store, execution_store))
        if not _same_group(members):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)

        async def settle(group: StateGroupTransaction) -> ToolOperationRecord:
            await turns.guard_step_in_transaction(
                group.transaction(store), key, generation=generation, principal=principal,
            )
            verified = await self._execution.require_native_subagent_terminal(
                group.transaction(execution_store), parent_id=key.turn_id,
                invocation_id=original.tool_call_id, principal=principal, expected=child,
            )
            terminal_at = verified.completed_at
            if terminal_at is None or (verified.status is ExecutionStatus.SUCCEEDED) != (result_payload is not None):
                raise AIError(ErrorCode.TOOL_RESULT_CONFLICT)
            return await tools.settle_recovered_subagent_in_transaction(
                group.transaction(tools.state_store), original, result_payload=result_payload,
                error_code=error_code, error_payload=error_payload, terminal_at=terminal_at,
            )

        return await store.storage_group.mutate(members, settle)

    async def commit_start_attempt_checkpoint(
        self,
        claim: ExecutionStartClaim,
        *,
        session_id: str | None = None,
        expected_cursor: ConversationCursor | None = None,
        expected_session: SessionRecord | None = None,
        admitted_turn: Callable[[SessionTurnRef], None] | None = None,
        _graph_launch: "_GraphLaunch | None" = None,
    ) -> ExecutionRecord:
        """Commit the initial execution start and optional recovery admission."""
        if _graph_launch is not None:
            if session_id is not None:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            repository = self._execution
            store = repository.state_store
            members = _dedupe_stores((store, *self.graph_authority.launch_stores(claim.execution_id, _graph_launch)))

            async def start(group: StateGroupTransaction) -> ExecutionRecord:
                started = await repository.claim_start_in_transaction(group.transaction(store), claim)
                await self.graph_authority.guard_launch(group, claim.execution_id, _graph_launch)
                return started

            return await store.storage_group.mutate(members, start)
        return await self.commit_start_checkpoint(
            claim,
            session_id=session_id,
            expected_cursor=expected_cursor,
            expected_session=expected_session, admitted_turn=admitted_turn,
        )

    async def commit_recovery_handoff(
        self,
        checkpoint: ExecutionRecord,
        *,
        expected_revision: int,
        producer_generation: int,
    ) -> ExecutionRecord:
        """Publish a worker's terminal handoff while its producer fence is held."""
        if (
            checkpoint.recovery_state is not ExecutionRecoveryState.HANDOFF
            or checkpoint.recovery.handoff_phase is not RecoveryHandoffPhase.PREPARED
            or checkpoint.recovery.terminal_handoff is None
            or checkpoint.revision != expected_revision + 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "recovery_handoff_checkpoint_not_prepared_or_successor"},
            )
        if isinstance(self._execution, ExecutionRepositoryImpl):
            await self._execution.prepare_content(checkpoint)
        stores = (self._execution.state_store,)

        async def operation() -> ExecutionRecord:
            async def mutate(group: StateGroupTransaction) -> ExecutionRecord:
                await self._execution.require_execution_producer_in_transaction(
                    group.transaction(self._execution.state_store),
                    checkpoint.execution_id,
                    expected_producer_generation=producer_generation,
                )
                return await self._execution.compare_and_swap_in_transaction(
                    group.transaction(self._execution.state_store),
                    checkpoint.execution_id,
                    tenant_id=self._tenant_id,
                    expected_revision=expected_revision,
                    next_record=checkpoint,
                )
            return await stores[0].storage_group.mutate(stores, mutate)

        async def readback() -> CommitObservation[object]:
            observed = await self._execution.get_recovery(checkpoint.execution_id, tenant_id=self._tenant_id)
            if observed == checkpoint:
                return CommitObservation(DurableCommitState.COMMITTED)
            return CommitObservation(DurableCommitState.NOT_COMMITTED)

        await commit_or_raise(operation, readback, background_tasks=self._background_tasks)
        return checkpoint

    async def _reconcile_start_unknown(
        self,
        claim: ExecutionStartClaim,
        *,
        session_id: str | None,
        expected_cursor: ConversationCursor | None,
        expected_session: SessionRecord | None = None,
    ) -> ExecutionRecord | None:
        execution = await read_execution(self._execution,
            claim.execution_id,
            tenant_id=self._tenant_id,
        )
        if execution is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "start_reconciliation_execution_missing"},
            )
        if (
            execution.status is ExecutionStatus.PENDING_START
            and execution.revision == claim.expected_revision
            and execution.event_seq == claim.expected_event_seq
        ):
            return None
        if (
            execution.status is not ExecutionStatus.STARTED
            or execution.revision != claim.expected_revision + 1
            or execution.event_seq != claim.expected_event_seq + 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "started_execution_state_or_revision_mismatch"},
            )
        idempotency = await self._execution.get_start_idempotency(claim)
        if idempotency is None or idempotency.status is not IdempotencyStatus.STARTED:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "started_execution_idempotency_receipt_missing_or_not_started"},
            )
        started_events = await self._events.list(
            claim.execution_id,
            tenant_id=self._tenant_id,
            after_event_seq=claim.expected_event_seq,
            limit=1,
        )
        if (
            len(started_events.items) != 1
            or started_events.items[0].event_seq != claim.expected_event_seq + 1
            or started_events.items[0].event_type
            != ExecutionEventType.EXECUTION_STARTED.value
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "execution_started_event_missing_or_inconsistent"},
            )
        if session_id is not None:
            session = await load_command_session(self._conversation, session_id, tenant_id=self._tenant_id)
            if (session is None or session.session_id != session_id or session.active_execution_id != claim.execution_id
                    or session.continuation != expected_cursor):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "started_session_occupancy_or_cursor_mismatch"},
                )
            if expected_session is not None:
                _require_session_capture(session, expected_session)
        return execution

    async def _admit_split_start(
        self,
        session_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        expected: ConversationCursor | None,
        expected_session: SessionRecord | None = None,
    ) -> None:
        session = await self._conversation.get(session_id, tenant_id=tenant_id)
        if session is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        if expected_session is not None:
            _require_session_capture(session, expected_session)
        owner_id = session.active_execution_id
        if owner_id not in {None, execution_id}:
            owner = await self._execution.get(owner_id, tenant_id=tenant_id)
            if (
                owner is None
                or owner.session_id != session_id
                or owner.parent_execution_id is not None
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "split_start_session_occupant_missing_or_wrong_owner"},
                )
            if owner.status not in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                if session.status is not SessionStatus.OPEN:
                    raise AIError(ErrorCode.SESSION_CONFLICT)
                raise AIError(ErrorCode.SESSION_BUSY)
            await self._conversation.release_execution(
                session_id,
                tenant_id=tenant_id,
                execution_id=owner.execution_id,
                history_unavailable=owner.invalidates_session_history,
                require_turn_commit=owner.conversation,
            )
        await self._conversation.admit_execution(
            session_id,
            tenant_id=tenant_id,
            execution_id=execution_id,
            expected=expected,
            expected_session=expected_session,
        )


def _require_session_capture(current: SessionRecord, expected: SessionRecord) -> None:
    if current.session_id != expected.session_id:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "session_capture_identity_mismatch"},
        )
    if current.owner_principal_id != expected.owner_principal_id:
        raise AIError(ErrorCode.AUTHORIZATION_DENIED)
    if current.agent_id != expected.agent_id:
        raise AIError(ErrorCode.SESSION_BINDING_MISMATCH)
    if current.cwd != expected.cwd:
        raise AIError(ErrorCode.SESSION_CONFLICT)


__all__ = ["StartStateCommands"]
