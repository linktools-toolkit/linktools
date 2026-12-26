#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime AgentRunStore orchestration over durable archives."""

import asyncio
import json
from copy import deepcopy
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING, TypeVar, cast
from uuid import uuid4

from linktools.core import environ
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore, StepEvent as NativeStepEvent

from ..core import canonical_json_bytes
from ..errors import AIError, ErrorCode
from ..model.messages import decode_model_messages
from ._transcript_staging import MessageArchive, StagedTranscript
from ._model_interaction import (
    StagedContextInline,
    StagedContextSpan,
    StagedModelInteraction,
)
from ._conversation_persistence import ConversationPersistence
from ._checkpoint_persistence import CheckpointPersistence
from ._official_step_reader import OfficialStepReader
from ._trace_persistence import TracePersistence
from .contracts import ExecutionTerminalPublication
from .contracts import (
    ContextProjection,
    ExecutionRecord,
    ExecutionRepository,
    ExecutionRunSealHead,
    LoadedContextMessage,
    LoadedModelContext,
    ModelInteractionRecord,
    TranscriptMessageRef,
    TranscriptOrigin,
    TranscriptSpanRef,
)
from ._execution_repository import ExecutionRepositoryImpl
from .durability import (
    CommitObservation,
    DurableCommitState,
    await_owned_task,
    run_durable_commit,
)
from ._projection_payload import decode_projection_payload, encode_projection_payload
from ._run_registration import RunRegistrationStore
from ._plan import PersistenceDomain
from ._archive import PreparedArchive
from ._message_root import NativeMessageRoot
from ._step_projection_contracts import (
    CapturedExecutionProjection,
    ExecutionProjectionBatch,
    ExecutionTerminalSealPlan,
    PreparedExecutionProjection,
    PreparedAgentRunCheckpoint,
    PreparedAgentRunCheckpointBatch,
    _ProjectionOffset,
)
from ._staging_step_archive import InMemoryStepArchive, StagingAgentRunStore
from ._step_archive_lock import LockOrderError, _AgentRunHistoryLock
from ._step_archive import (
    StateStepArchive,
    _LocalExecutionTerminalSeal,
    _AgentRunDurabilityFlight,
    _AgentRunDurabilityKind,
    _AgentRunProjectionFlight,
    _StepArchiveBatch,
    _materialize_checkpoint,
    _sync_projection,
)
from ._step_contracts import AgentRunCheckpoint, AgentRunRecord, StepEvent, AgentRunStore
from ._native_checkpoint import NativeCheckpoint
from ._native_event_reference import NativeEventReferences
from ._step_store import SqlStepStore, StepRunAlreadyRegistered, StepWriteReceipt
from ..steps import NativeStepSource
from ._sql import SqlStateStore
from .state import StateGroupTransaction, StateTransaction, StateStore, StoredRecord

if TYPE_CHECKING:
    from .capabilities import RuntimeCapabilityWrites
    from ..execution import ModelInteractionSubscription

_logger = environ.get_logger("ai.runtime.state.run_store")
_BoundaryResult = TypeVar("_BoundaryResult")


class _ModelInteractionSubscription:
    def __init__(self, remove: Callable[["_ModelInteractionSubscription"], None]) -> None:
        self._remove = remove
        self._generation = 0
        self._changed = asyncio.Event()
        self._closed = False

    @property
    def generation(self) -> int:
        return self._generation

    def publish(self) -> None:
        if not self._closed:
            self._generation += 1
            self._changed.set()

    async def wait(self, after_generation: int) -> int:
        if (isinstance(after_generation, bool) or not isinstance(after_generation, int)
                or after_generation < 0 or after_generation > self._generation):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        while self._generation <= after_generation and not self._closed:
            self._changed.clear()
            await self._changed.wait()
        if self._closed:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, retryable=False)
        return self._generation

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._remove(self)
            self._changed.set()


class RuntimeAgentRunStore(AgentRunStore):
    """Route staging facts to their owning durable StateStore archive."""

    def __init__(
        self,
        staging: StagingAgentRunStore,
        *,
        conversation_archive: AgentRunStore | None,
        execution_archive: AgentRunStore | None,
        execution_repository: ExecutionRepository | None = None,
        tenant_id: str | None = None,
        run_registrations: "RunRegistrationStore | None" = None,
    ) -> None:
        self.run_registrations = run_registrations
        self._run_sources: dict[str, RunRecord] = {}
        self.capability_writes: RuntimeCapabilityWrites | None = None
        self.capability_revisions: dict[str, int] = {}
        self._staging = staging
        self.conversation_persistence = ConversationPersistence(conversation_archive)
        self._execution_repository = execution_repository
        self._native_step_source: NativeStepSource | None = None
        self._pending_producer_guard: Callable[[str, int, bool], bool] | None = None
        self._tenant_id = tenant_id
        self._archives: dict[PersistenceDomain, AgentRunStore] = {}
        if conversation_archive is not None:
            self._archives[PersistenceDomain.CONVERSATION] = conversation_archive
        if execution_archive is not None:
            self._archives[PersistenceDomain.TRACE] = execution_archive
        self._initialized = False
        self._preflight = False
        self._execution_producers: dict[str, tuple[str, int]] = {}
        self._step_boundaries: dict[str, Callable[..., Awaitable[StepWriteReceipt | None]]] = {}
        self._step_boundary_guards: dict[str, Callable[[], None]] = {}
        self._projection_confirmations: dict[str, Callable[[StateStore, StoredRecord, StoredRecord], None]] = {}
        self._model_progress: dict[str, Callable[[tuple[ModelInteractionRecord, ...] | None], None]] = {}
        self._atomic_step_runs: set[str] = set()
        self._execution_persistence: dict[str, tuple[bool, bool, bool]] = {}
        self._checkpoint_transcript_starts: dict[str, int] = {}
        self._checkpoint_transcript_runs: dict[str, str] = {}
        self._model_interaction_subscriptions: dict[str, set[_ModelInteractionSubscription]] = {}
        self._durability_flights: dict[str, _AgentRunDurabilityFlight] = {}
        self._background_tasks: set[asyncio.Task[object]] = set()
        self._terminal_seals: dict[str, _LocalExecutionTerminalSeal] = {}
        self._history_lock = _AgentRunHistoryLock()
        self.trace_persistence = TracePersistence(
            execution_archive, history_lock=self._history_lock,
            ensure_ready=self._ensure_business,
            require_mutable=self._ensure_run_mutable,
            has_flight=lambda run_id: run_id in self._durability_flights,
            flush_boundary=self.flush_execution_projection,
            capture=self.capture_buffered_execution_projection,
            publish=self.publish_buffered_execution_projection,
            resolve_run=self._canonical_trace_run,
            background_tasks=self._background_tasks,
        )
        self.checkpoint_persistence = CheckpointPersistence(
            staging, native_checkpoints=lambda run_id: self.execution_persistence(run_id)[1],
        )
        for archive in self._archives.values():
            if isinstance(archive, StateStepArchive):
                archive.bind_history_lock(self._history_lock)

    def bind_step_store(self, store: StepStore) -> None:
        """Use the same official StepStore as the run's StepPersistence capability."""
        self.checkpoint_persistence.bind_step_store(store)
        self._native_step_source = None
        if type(store) is SqlStepStore and self._execution_repository is not None:
            state = self._execution_repository.state_store
            if isinstance(state, SqlStateStore) and state.context.engine is store.storage_context.engine:
                self._native_step_source = store.backup_source
        if isinstance(store, SqlStepStore):
            for archive in self._archives.values():
                if (isinstance(archive, StateStepArchive)
                        and isinstance(archive.state_store, SqlStateStore)
                        and archive.state_store.context.engine is store.storage_context.engine):
                    archive.attach_native_step_store(store)

    @property
    def native_step_source(self) -> NativeStepSource | None:
        """Admitted built-in checkpoint owner, without querying native tables."""
        return self._native_step_source

    def validate_native_step_source(self, source: NativeStepSource | None) -> None:
        """Prevent a restored execution from using a different native owner."""
        if source is not None and source != self.native_step_source:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

    @property
    def step_store(self) -> StepStore:
        return self.checkpoint_persistence.step_store

    def bind_step_boundary(
        self, run_id: str, commit: Callable[..., Awaitable[StepWriteReceipt | None]],
        require_active: Callable[[], None], *,
        confirm_projection: Callable[[StateStore, StoredRecord, StoredRecord], None] | None = None,
    ) -> None:
        """Bind the admitted Runtime's single short-transaction boundary."""
        if run_id not in self._execution_producers:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._step_boundaries[run_id] = commit
        self._step_boundary_guards[run_id] = require_active
        if confirm_projection is not None:
            self._projection_confirmations[run_id] = confirm_projection
        else:
            self._projection_confirmations.pop(run_id, None)

    def activate_step_boundary(self, run_id: str) -> None:
        """Use local prechecks only when the actual model/leaf writer fences dispatch."""
        if run_id in self._step_boundaries:
            self._atomic_step_runs.add(run_id)

    def step_boundary(self, run_id: str) -> Callable[..., Awaitable[StepWriteReceipt | None]] | None:
        return self._step_boundaries.get(run_id)

    def can_share_native_start(self, run_id: str, native: StepStore) -> bool:
        archive = self._archives.get(PersistenceDomain.TRACE)
        return (run_id in self._step_boundaries and run_id in self._execution_producers
                and all(self.execution_persistence(run_id)[1:]) and isinstance(archive, StateStepArchive)
                and archive.can_share_native_start(native))

    def can_join_step_projection(self, run_id: str) -> bool:
        """Admit only synchronous Trace backed by the native transaction group."""
        return (run_id in self._step_boundaries
                and self.trace_persistence.synchronous(run_id)
                and self._shares_step_projection(self._archive_for_run(PersistenceDomain.TRACE, run_id)))

    def can_join_graph_step_projection(self) -> bool:
        """Check that configured Trace can join a native Graph transaction."""
        archive = self._archives.get(PersistenceDomain.TRACE)
        return (isinstance(archive, StateStepArchive) and archive.can_share_native_start(self.step_store)
                and self._shares_step_projection(archive))

    def _shares_step_projection(self, archive: AgentRunStore | OfficialStepReader | None) -> bool:
        native = self.step_store
        return (isinstance(native, SqlStepStore)
                and isinstance(archive, StateStepArchive)
                and isinstance(archive.state_store, SqlStateStore)
                and self._execution_repository is not None
                and self._execution_repository.state_store.storage_group is archive.state_store.storage_group
                and archive.state_store.context.engine is native.storage_context.engine
                and all(store.storage_group is archive.state_store.storage_group
                        for store in archive.transaction_stores))

    @classmethod
    def project_native_event(cls, source: NativeStepEvent, *, event_index: int) -> StepEvent:
        return NativeEventReferences.project(source, event_index=event_index)

    async def stage_native_event(self, run: RunRecord, source: NativeStepEvent, event: StepEvent) -> None:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not self.can_share_native_start(run.run_id, self.step_store) or not isinstance(archive, StateStepArchive):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        await archive.stage_native_event(run, source, event)

    @asynccontextmanager
    async def native_event_publication(self, run_id: str) -> AsyncIterator[None]:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            yield
        else:
            async with archive.native_event_publication(run_id):
                yield

    def has_pending_native_start(self, run_id: str) -> bool:
        archive = self._archives.get(PersistenceDomain.TRACE)
        return isinstance(archive, StateStepArchive) and archive.has_pending_native_start(run_id)

    def step_event_receipt(self, run_id: str) -> StepWriteReceipt | None:
        archive = self._archives.get(PersistenceDomain.TRACE)
        return archive.native_event_receipt(run_id) if isinstance(archive, StateStepArchive) else None

    def release_step_event_receipt(self, run_id: str) -> None:
        """Release settled lifecycle proof, without releasing business staging."""
        archive = self._archives.get(PersistenceDomain.TRACE)
        if isinstance(archive, StateStepArchive):
            archive.release_native_event_receipt(run_id)

    def _canonical_trace_run(self, run: AgentRunRecord) -> AgentRunRecord:
        if (run.agent_run_id not in self._step_boundaries
                or not self.can_share_native_start(run.agent_run_id, self.step_store)):
            return run
        source = self._staging.native_run_local(run.agent_run_id)
        if source is None:
            return run
        if replace(run, metadata=source.metadata) != source:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "canonical_trace_source_mismatch"},
            )
        return source

    def _confirm_native_event_projection(self, events: Sequence[StepEvent]) -> None:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if isinstance(archive, StateStepArchive):
            receipts = archive.confirm_native_event_projection(events)
            if not receipts:
                return
            native = self.step_store
            if not isinstance(native, SqlStepStore):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            for receipt in receipts:
                source = native.run_from_receipt(receipt)
                if source is not None:
                    self.checkpoint_persistence.reader.confirm_run(source)
                    self._staging.adopt_native_run_local(OfficialStepReader.project_run(source))

    def stage_run_source(self, record: RunRecord) -> None:
        """Retain admitted metadata without claiming a native boundary committed."""
        previous = self._run_sources.get(record.run_id)
        if previous is not None and previous != record:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._run_sources[record.run_id] = deepcopy(record)

    def confirm_step_run(self, record: RunRecord, *, receipt: StepWriteReceipt | None = None) -> None:
        """Reuse a successful official registration only for this Runtime's owned run."""
        if record.run_id in self._execution_producers:
            native = self.step_store
            source = (native.run_from_receipt(receipt) if receipt is not None
                      else native.confirmed_run(record.run_id)) if isinstance(native, SqlStepStore) else record
            if source is not None and source.run_id != record.run_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            if source is None:
                self.invalidate_step_run(record.run_id)
                return
            self.stage_run_source(source)
            self.checkpoint_persistence.reader.confirm_run(source)
            archive = self._archives.get(PersistenceDomain.TRACE)
            if self.execution_persistence(source.run_id)[1] and isinstance(archive, StateStepArchive):
                if receipt is not None:
                    archive.confirm_native_event_source(receipt)
                    if isinstance(native, SqlStepStore) and native.started_from_receipt(receipt) is not None:
                        self._staging.adopt_native_run_local(OfficialStepReader.project_run(source))

    def confirm_step_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        """Reuse a successful official write without treating a failed write as confirmed."""
        if snapshot.run_id in self._execution_producers:
            self.checkpoint_persistence.reader.confirm_snapshot(snapshot)

    def confirm_graph_step_trace_source(
        self, agent_run_id: str, producer_generation: int, root: NativeMessageRoot,
        messages: Sequence[ModelMessage], *, resumed: bool = False,
    ) -> None:
        """Offer committed native bytes to the original live Trace producer."""
        producer = self._execution_producers.get(agent_run_id)
        if producer is None or producer[1] != producer_generation:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        archive = self._archives.get(PersistenceDomain.TRACE)
        native = self.step_store
        snapshot = MessageArchive().snapshot(messages)
        digest, size = snapshot.encoded_digest()
        if (not isinstance(archive, StateStepArchive) or not isinstance(native, SqlStepStore)
                or root.count != len(snapshot)
                or not native.can_reuse_message_root(root, raw_digest=digest, raw_size=size)):
            if resumed:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "run_persistence", "reason": "resumed_message_root_not_reusable"},
                )
            return
        offset = self.trace_persistence.offsets.setdefault(agent_run_id, _ProjectionOffset())
        if resumed:
            offset.graph_resumed_source = producer_generation, root, snapshot
        previous = offset.graph_step_source
        if previous is None or previous[0] != producer_generation or previous[1].count <= root.count:
            offset.graph_step_source = producer_generation, root, snapshot

    def invalidate_step_run(self, run_id: str) -> None:
        """Discard confirmed data when a source operation has an uncertain outcome."""
        self.checkpoint_persistence.reader.invalidate_run(run_id)

    def bind_pending_producer_guard(self, guard: Callable[[str, int, bool], bool]) -> None:
        """Bind the Runtime-owned authority for turns not yet persisted."""
        self._pending_producer_guard = guard

    def bind_execution_producer(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        conversation: bool = True, restart_checkpoints: bool = True, durable_trace: bool = True,
        model_progress: Callable[[tuple[ModelInteractionRecord, ...] | None], None] | None = None,
    ) -> None:
        if not agent_run_id or not execution_id or isinstance(producer_generation, bool) or producer_generation < 0:
            raise ValueError("execution producer identity is invalid")
        value = (execution_id, producer_generation)
        previous = self._execution_producers.get(agent_run_id)
        if previous is not None and (previous[0] != execution_id or previous[1] > producer_generation):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self.bind_execution_persistence(
            agent_run_id, conversation=conversation, restart_checkpoints=restart_checkpoints,
            durable_trace=durable_trace,
        )
        if previous is not None and previous != value:
            self.invalidate_step_run(agent_run_id)
        self._execution_producers[agent_run_id] = value
        if model_progress is not None:
            self._model_progress[agent_run_id] = model_progress
        else:
            self._model_progress.pop(agent_run_id, None)

    @property
    def supports_committed_model_progress(self) -> bool:
        return type(self._archives.get(PersistenceDomain.TRACE)) is ModelInteractionStateStepArchive

    def _report_model_progress(
        self, agent_run_id: str, producer: tuple[str, int | None],
        records: tuple[ModelInteractionRecord, ...] | None,
    ) -> None:
        if self._execution_producers.get(agent_run_id) != producer:
            return
        observer = self._model_progress.get(agent_run_id)
        if observer is not None:
            try:
                observer(records)
            except Exception:
                _logger.warning("committed model progress publication failed", exc_info=True)

    def bind_execution_persistence(
        self, agent_run_id: str, *, conversation: bool, restart_checkpoints: bool, durable_trace: bool,
    ) -> None:
        """Bind the admitted execution's guarantees without granting producer ownership."""
        if not isinstance(agent_run_id, str) or not agent_run_id:
            raise ValueError("AgentRun identity is required")
        persistence = (conversation, restart_checkpoints, durable_trace)
        if any(not isinstance(value, bool) for value in persistence):
            raise TypeError("execution persistence guarantees must be bool")
        previous = self._execution_persistence.get(agent_run_id)
        if previous is not None and previous != persistence:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._execution_persistence[agent_run_id] = persistence

    def execution_persistence(
        self, agent_run_id: str, *, declared: tuple[bool, bool, bool] | None = None,
    ) -> tuple[bool, bool, bool]:
        """Return admitted guarantees, or the actual configuration for a new run."""
        if declared is None:
            declared = (True, False, PersistenceDomain.TRACE in self._archives)
        return self._execution_persistence.get(agent_run_id, declared)

    def _archive_for_run(self, domain: PersistenceDomain, agent_run_id: str) -> AgentRunStore | OfficialStepReader | None:
        conversation, restart, trace = self.execution_persistence(agent_run_id)
        if (domain is PersistenceDomain.CONVERSATION and not conversation
                or domain is PersistenceDomain.CHECKPOINT and not restart
                or domain is PersistenceDomain.TRACE and not trace):
            return None
        if domain is PersistenceDomain.CHECKPOINT:
            return self.checkpoint_persistence.reader
        return self._archives.get(domain)

    def execution_producer_generation(self, agent_run_id: str, *, execution_id: str) -> int | None:
        producer = self._execution_producers.get(agent_run_id)
        if producer is None:
            return None
        if producer[0] != execution_id:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return producer[1]

    def latest_local_producer_generation(self, *, execution_id: str) -> int | None:
        """Return the newest admitted producer still retained by this Runtime."""
        return max((generation for owner, generation in self._execution_producers.values()
                    if owner == execution_id), default=None)

    def require_active_capability_run(self, agent_run_id: str, execution_id: str) -> None:
        """Require a locally owned active run before binding optional writers."""
        producer = self._execution_producers.get(agent_run_id)
        if producer is None or producer[0] != execution_id:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        self._ensure_run_mutable(agent_run_id)

    def has_active_execution_producer(self, execution_id: str) -> bool:
        """Whether an execution still owns any local run producer."""
        return any(owner == execution_id for owner, _ in self._execution_producers.values())

    async def require_active_producer(self, agent_run_id: str, *, authoritative: bool = False) -> None:
        """Require retained ownership or fresh source control; writes keep their CAS."""
        producer = self._execution_producers.get(agent_run_id)
        if producer is None:
            return
        await self._ensure_business()
        if agent_run_id in self._atomic_step_runs and not authoritative:
            self._step_boundary_guards[agent_run_id]()
            return
        if self._pending_producer_guard is not None and self._pending_producer_guard(*producer, False):
            return
        if type(self._execution_repository) is not ExecutionRepositoryImpl:
            await self._require_active_execution_producer(
                agent_run_id=agent_run_id, execution_id=producer[0],
                producer_generation=producer[1], allow_cancelling=False, authoritative=True,
            )
            return
        await self._require_active_execution_producer(
            agent_run_id=agent_run_id, execution_id=producer[0],
            producer_generation=producer[1], allow_cancelling=False, authoritative=True,
        )
        # The entered scope owns deadline policy. Recheck its local permission
        # after the source await rather than inventing a second freshness timer.
        if self._pending_producer_guard is not None:
            self._pending_producer_guard(*producer, False)
        if self._execution_producers.get(agent_run_id) != producer:
            raise AIError(ErrorCode.STORAGE_CONFLICT)

    async def initialize(self) -> None:
        self.checkpoint_persistence.reader.clear_confirmed_runs()
        self._run_sources.clear()
        self._step_boundaries.clear()
        self._step_boundary_guards.clear()
        self._projection_confirmations.clear()
        self._model_progress.clear()
        self._atomic_step_runs.clear()
        self._checkpoint_transcript_starts.clear()
        self._checkpoint_transcript_runs.clear()
        await self._staging.initialize()
        for archive in self._archives.values():
            await archive.initialize()
        self.trace_persistence.reset()
        self._durability_flights.clear()
        self._terminal_seals.clear()
        self._preflight = False
        self._initialized = True

    async def prepare_archives(self, *, defer_trace: bool = False) -> None:
        """Prepare writable execution resources before admitting any turns.

        A detached Trace observer can open its own group on first use. A
        group owned by Conversation or Execution still opens here even when
        it also contains Trace.
        """
        await self._ensure_business()
        groups = dict.fromkeys(
            archive.state_store.storage_group
            for domain, archive in self._archives.items()
            if isinstance(archive, StateStepArchive)
            and not (defer_trace and domain is PersistenceDomain.TRACE)
        )
        if isinstance(self._execution_repository, ExecutionRepositoryImpl):
            groups.setdefault(self._execution_repository.state_store.storage_group)
        for group in groups:
            await group.open_archive(create=True)

    async def validate_integrity(self) -> None:
        await self._ensure_business()
        for archive in self._archives.values():
            if isinstance(archive, StateStepArchive):
                await archive.validate_integrity()

    def register_context_baseline(
        self, agent_run_id: str, context: LoadedModelContext,
        *, source_run: RunRecord | None = None,
    ) -> None:
        if source_run is not None:
            try:
                raw_start = source_run.metadata["linktools.transcript_start"]
                start = int(raw_start)
                if str(start) != raw_start or start < 0:
                    raise ValueError("invalid snapshot transcript boundary")
            except (KeyError, TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "context_baseline_decode_failed"},
                ) from error
            self._checkpoint_transcript_starts[agent_run_id] = start
            self._checkpoint_transcript_runs[agent_run_id] = source_run.metadata.get(
                "linktools.transcript_run_id", source_run.run_id,
            )
        native = self.checkpoint_persistence.step_store if self._native_step_source is not None else None
        if isinstance(native, SqlStepStore):
            if source_run is not None:
                native.inherit_snapshot_baseline(agent_run_id, source_run_id=source_run.run_id)
            elif isinstance(context.archive_root, NativeMessageRoot) and context.archive_digest is not None:
                native.seed_snapshot_baseline(agent_run_id, context.archive_root, raw_digest=context.archive_digest)
        for archive in self._archives.values():
            if isinstance(archive, StateStepArchive):
                archive.register_context_baseline(agent_run_id, context)

    def checkpoint_transcript_start(self, agent_run_id: str, *, initial_history_count: int) -> int:
        """Keep the original turn boundary even when sticky history was trimmed."""
        return self._checkpoint_transcript_starts.get(agent_run_id, initial_history_count)

    def checkpoint_transcript_run_id(self, agent_run_id: str) -> str:
        """Identify the first native run in the logical turn, without an attempt chain."""
        return self._checkpoint_transcript_runs.get(agent_run_id, agent_run_id)

    async def register_agent_run(
        self, record: AgentRunRecord, *, execution_id: str | None = None,
    ) -> None:
        await self._ensure_business()
        if self.run_registrations is not None:
            source = self._run_sources.get(record.agent_run_id)
            if source is None:
                source = await self.run_registrations.get(record.agent_run_id)
            if source is None:
                source = RunRecord(run_id=record.agent_run_id, conversation_id=record.agent_conversation_id,
                                   parent_run_id=record.parent_agent_run_id, agent_name=record.agent_id,
                                   metadata=dict(record.metadata), started_at=record.started_at)
            for archive in self._archives.values():
                if isinstance(archive, StateStepArchive):
                    archive.remember_run_registration(source)
        observed_transcript: StagedTranscript | None = None
        events: Sequence[StepEvent] = ()
        offset: _ProjectionOffset | None = None
        # Native recovery starts a new single-shot run. Its source history was
        # already admitted before execution; this identity has no prior tail.
        execution = (None if self.execution_persistence(record.agent_run_id)[1]
                     else self._archive_for_run(PersistenceDomain.TRACE, record.agent_run_id))
        if execution is not None and execution_id is not None:
            public_run = await execution.get_agent_run(agent_run_id=record.agent_run_id)
            if public_run is not None:
                if _agent_run_identity(public_run) != _agent_run_identity(record):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                producer = self._execution_producers.get(record.agent_run_id)
                if (isinstance(execution, StateStepArchive) and producer is not None
                        and self._staging.get_agent_run_local(record.agent_run_id) is None):
                    await execution.interrupt_model_interactions(
                        agent_run_id=record.agent_run_id, execution_id=producer[0],
                        producer_generation=producer[1],
                    )
                events = await execution.list_events(agent_run_id=record.agent_run_id)
                if type(execution) in (StateStepArchive, ModelInteractionStateStepArchive):
                    messages = await execution.transcript_repository.load_messages(record.agent_run_id)
                else:
                    messages = tuple([message async for message in execution.iter_messages(agent_run_id=record.agent_run_id)])
                pending = None
                pending_keys = ()
                if isinstance(execution, StateStepArchive):
                    head = await execution.transcript_repository.get_head(record.agent_run_id)
                    if head is not None:
                        pending, pending_keys = await execution.transcript_repository.load_pending(head)
                observed_transcript = StagedTranscript(messages, pending, pending_keys)
                offset = _ProjectionOffset(
                    events=len(events), checkpoints=0, transcript_messages=len(messages),
                    interactions=await execution.model_interaction_count(agent_run_id=record.agent_run_id),
                )
        async with self._history_lock.hold(record.agent_run_id):
            self._ensure_run_mutable(record.agent_run_id)
            new_registration = self._staging.get_agent_run_local(record.agent_run_id) is None
            self._staging.register_agent_run_local(record)
            if new_registration:
                if observed_transcript is not None:
                    self._staging.stage_transcript(record.agent_run_id, observed_transcript)
                for event in events:
                    self._staging.append_event_local(event)
                if offset is not None:
                    configured = self.trace_persistence.offsets.get(record.agent_run_id)
                    if configured is not None:
                        offset.observation_batch_size = configured.observation_batch_size
                        offset.observation_flush_interval = configured.observation_flush_interval
                    self.trace_persistence.offsets[record.agent_run_id] = offset
                else:
                    self.trace_persistence.mark_dirty(record.agent_run_id)
        self._publish_model_interaction_change(record.agent_run_id)

    async def get_agent_run(self, *, agent_run_id: str) -> AgentRunRecord | None:
        await self._ensure_business()
        if self.trace_persistence.failed_admission_settled(agent_run_id):
            for domain in (PersistenceDomain.CHECKPOINT, PersistenceDomain.TRACE):
                archive = self._archive_for_run(domain, agent_run_id)
                if archive is not None:
                    run = await archive.get_agent_run(agent_run_id=agent_run_id)
                    if run is not None:
                        return run
            return None
        return await self._staging.get_agent_run(agent_run_id=agent_run_id)

    async def list_agent_runs(
        self, *, parent_agent_run_id: str | None = None, agent_conversation_id: str | None = None
    ) -> list[AgentRunRecord]:
        await self._ensure_business()
        return await self._staging.list_agent_runs(parent_agent_run_id=parent_agent_run_id, agent_conversation_id=agent_conversation_id)

    async def append_event(
        self,
        event: StepEvent,
        *,
        execution_id: str | None = None,
    ) -> None:
        await self._ensure_business()
        del execution_id
        async with self._history_lock.hold(event.agent_run_id):
            self._ensure_run_mutable(event.agent_run_id)
            self._staging.append_event_local(event)
            self.trace_persistence.mark_dirty(event.agent_run_id)

    async def list_events(self, *, agent_run_id: str) -> list[StepEvent]:
        await self._ensure_business()
        return await self._staging.list_events(agent_run_id=agent_run_id)

    async def save_checkpoint(
        self, checkpoint: AgentRunCheckpoint, *, execution_id: str | None = None,
        producer_generation: int | None = None,
    ) -> None:
        await self._settle_observation_boundary(self._save_checkpoint(
            checkpoint, execution_id=execution_id, producer_generation=producer_generation,
        ))

    async def _save_checkpoint(
        self, checkpoint: AgentRunCheckpoint, *, execution_id: str | None = None,
        producer_generation: int | None = None,
    ) -> None:
        """Stage the independent Trace/Conversation view, never a recovery write."""
        await self._ensure_business()
        while True:
            async with self._history_lock.hold(checkpoint.agent_run_id):
                # A revoked producer still captures its already-observed tail.
                # This local view grants neither publication nor another dispatch.
                if (execution_id is not None and producer_generation is not None
                        and self._execution_producers.get(checkpoint.agent_run_id)
                        != (execution_id, producer_generation)):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                existing = self._durability_flights.get(checkpoint.agent_run_id)
                if existing is None:
                    self._ensure_run_mutable(checkpoint.agent_run_id)
                    self._staging.save_checkpoint_local(checkpoint)
                    self.trace_persistence.mark_dirty(checkpoint.agent_run_id)
                    self._trim_checkpoint_staging_locked(checkpoint.agent_run_id)
                    return
                completion = existing.completion
            await asyncio.shield(completion)

    async def _require_active_execution_producer(
        self, *, agent_run_id: str, execution_id: str, producer_generation: int,
        allow_cancelling: bool = True, authoritative: bool = False,
    ) -> None:
        """Check control authority before advancing a run without a durable checkpoint."""
        if (self._pending_producer_guard is not None
                and self._pending_producer_guard(execution_id, producer_generation, allow_cancelling)):
            return
        repository = self._execution_repository
        if repository is None or self._tenant_id is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "execution_repository_or_tenant_missing"},
            )

        await repository.require_active_producer(
            execution_id, tenant_id=self._tenant_id, expected_producer_generation=producer_generation,
            allow_cancelling=allow_cancelling, fresh=authoritative,
        )


    async def latest_checkpoint(self, *, agent_run_id: str, include_interrupted: bool = False) -> AgentRunCheckpoint | None:
        await self._ensure_business()
        if not self.execution_persistence(agent_run_id)[1]:
            return await self._staging.latest_checkpoint(
                agent_run_id=agent_run_id, include_interrupted=include_interrupted,
            )
        return await self.checkpoint_persistence.reader.latest_checkpoint(
            agent_run_id=agent_run_id, include_interrupted=include_interrupted,
        )

    async def conversation_checkpoint(
        self, *, agent_run_id: str, include_interrupted: bool = False,
    ) -> AgentRunCheckpoint | None:
        """Publish Conversation's observations without inventing native transcript data."""
        staged = await self._staging.latest_checkpoint(agent_run_id=agent_run_id, include_interrupted=include_interrupted)
        if not self.execution_persistence(agent_run_id)[1]:
            return staged
        if staged is None or staged.context_messages is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "conversation_checkpoint_staged_context_missing"},
            )
        reader = self.checkpoint_persistence.reader
        native_run = await reader.get_run(run_id=agent_run_id)
        snapshot = await reader.latest_snapshot(run_id=agent_run_id, include_interrupted=include_interrupted)
        if snapshot is None:
            return None
        if native_run is None or native_run.run_id != snapshot.run_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "conversation_checkpoint_native_run_mismatch"},
            )
        checkpoint = reader.project_checkpoint(native_run, snapshot, include_transcript=False)
        try:
            messages = reader.project_checkpoint(native_run, snapshot).messages
        except AIError as error:
            if error.code is not ErrorCode.EXECUTION_HISTORY_UNAVAILABLE:
                raise
            # Sticky processors may remove the earlier native run's occurrences.
            # Conversation still owns its actual current observations; these do
            # not claim to reconstruct any deleted historical prefix.
            messages = staged.messages
        return replace(checkpoint, messages=messages, context_messages=staged.context_messages, idempotency_key=None)

    def stage_transcript(self, agent_run_id: str, transcript: StagedTranscript) -> None:
        self._staging.stage_transcript(agent_run_id, transcript)
        self.trace_persistence.mark_dirty(agent_run_id)

    def staged_transcript(self, agent_run_id: str) -> StagedTranscript | None:
        return self._staging.staged_transcript(agent_run_id)

    @property
    def trace_discarded(self) -> bool:
        return self._staging.trace_discarded

    def intern_payload(self, agent_run_id: str, payload: bytes) -> tuple[str, int]:
        return self._staging.intern_payload(agent_run_id, payload)

    def staged_payload(self, agent_run_id: str, digest: str) -> bytes:
        return self._staging.staged_payload(agent_run_id, digest)

    def stage_model_interaction(self, interaction: object) -> None:
        self._staging.stage_model_interaction(interaction)
        agent_run_id = getattr(interaction, "agent_run_id", None)
        if not isinstance(agent_run_id, str) or not agent_run_id:
            raise TypeError("staged model interaction has no AgentRun identity")
        self.trace_persistence.mark_dirty(agent_run_id)
        if self._archive_for_run(PersistenceDomain.TRACE, agent_run_id) is None:
            self._publish_model_interaction_change(agent_run_id)

    def prepare_model_interaction(self, interaction: object) -> None:
        self._staging.prepare_model_interaction(interaction)
        if not isinstance(interaction, StagedModelInteraction):
            raise TypeError("staged model interaction is invalid")
        self.trace_persistence.mark_dirty(interaction.agent_run_id)
        if self._archive_for_run(PersistenceDomain.TRACE, interaction.agent_run_id) is None:
            self._publish_model_interaction_change(interaction.agent_run_id)

    @property
    def model_interaction_history_available(self) -> bool:
        """Whether execution history has an archive separate from local staging."""
        return PersistenceDomain.TRACE in self._archives

    def subscribe_model_interactions(
        self, agent_conversation_id: str,
    ) -> "ModelInteractionSubscription":
        if not self._initialized or self._preflight:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, retryable=False)
        if not isinstance(agent_conversation_id, str) or not agent_conversation_id:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        def remove(subscription: _ModelInteractionSubscription) -> None:
            subscribers = self._model_interaction_subscriptions.get(agent_conversation_id)
            if subscribers is not None:
                subscribers.discard(subscription)
                if not subscribers:
                    self._model_interaction_subscriptions.pop(agent_conversation_id, None)

        subscription = _ModelInteractionSubscription(remove)
        self._model_interaction_subscriptions.setdefault(agent_conversation_id, set()).add(subscription)
        return subscription

    def _publish_model_interaction_change(self, agent_run_id: str) -> None:
        run = self._staging.get_agent_run_local(agent_run_id)
        if run is not None and run.agent_conversation_id is not None:
            for subscription in tuple(self._model_interaction_subscriptions.get(run.agent_conversation_id, ())):
                subscription.publish()

    async def list_model_interactions(
        self,
        *,
        agent_run_id: str,
        after_model_request_seq: int | None = None,
        limit: int | None = None,
    ) -> list[object]:
        await self._ensure_business()
        return await self._staging.list_model_interactions(
            agent_run_id=agent_run_id,
            after_model_request_seq=after_model_request_seq,
            limit=limit,
        )

    async def model_interaction_count(self, *, agent_run_id: str) -> int:
        await self._ensure_business()
        high_water = await self._staging.model_interaction_count(agent_run_id=agent_run_id)
        for domain in (PersistenceDomain.TRACE,):
            archive = self._archive_for_run(domain, agent_run_id)
            if archive is not None:
                high_water = max(high_water, await archive.model_interaction_count(agent_run_id=agent_run_id))
        return high_water


    async def resolve_model_interaction(
        self, interaction: object, *, include_client_requests: bool = False, include_content: bool = True,
    ) -> object:
        values = await self.resolve_model_interactions(
            (interaction,), include_client_requests=include_client_requests, include_content=include_content,
        )
        if len(values) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "model_interaction_cardinality_invalid"},
            )
        return values[0]

    async def resolve_model_interactions(
        self,
        interactions: Sequence[object],
        *,
        include_client_requests: bool = False,
        include_content: bool = True,
    ) -> list[object]:
        await self._ensure_business()
        values = tuple(interactions)
        if not values:
            return []
        if all(isinstance(value, StagedModelInteraction) for value in values):
            staged = tuple(
                value for value in values if isinstance(value, StagedModelInteraction)
            )
            agent_run_ids = {value.agent_run_id for value in staged}
            if len(agent_run_ids) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "model_interaction_mixed_run_identifiers"},
                )
            agent_run_id = staged[0].agent_run_id
            transcript = self._staging.staged_transcript(agent_run_id) if include_content else None
            local_messages = (() if transcript is None else transcript.messages)

            async def resolve_projection(projection):
                messages: list[ModelMessage] = []
                for item in projection.items:
                    if isinstance(item, StagedContextSpan):
                        if item.end > len(local_messages):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "run_persistence", "reason": "local_projection_range_out_of_bounds"},
                            )
                        messages.extend(local_messages[item.start : item.end])
                    elif isinstance(item, StagedContextInline):
                        decoded = decode_model_messages(
                            self._staging.staged_payload(
                                agent_run_id,
                                item.payload_digest,
                            )
                        )
                        messages.extend(decoded)
                    elif isinstance(item, TranscriptSpanRef):
                        refs = tuple(
                            TranscriptMessageRef(
                                item.source_domain,
                                item.owner_id,
                                index,
                            )
                            for index in range(item.start, item.end)
                        )
                        resolved = await self.resolve_transcript_message_refs(refs)
                        messages.extend(value.message for value in resolved)
                    else:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "run_persistence", "reason": "transcript_reference_not_available"},
                        )
                return tuple(messages)

            try:
                resolved_values: list[object] = []
                for value in staged:
                    request = None if not include_content or value.request_context is None else await resolve_projection(value.request_context)
                    response = (
                        None
                        if not include_content or value.response_context is None
                        else await resolve_projection(value.response_context)
                    )
                    resolved_values.append(
                        (
                            request,
                            response,
                            None if not include_content or value.request_envelope_digest is None else self._staging.staged_payload(
                                agent_run_id, value.request_envelope_digest,
                            ),
                            value.client_requests if include_client_requests else None,
                            None if value.stream_attempts is None else tuple([
                                None if not include_content or attempt.response_context is None
                                else await resolve_projection(attempt.response_context)
                                for attempt in value.stream_attempts
                            ]),
                        )
                    )
                return resolved_values
            except AIError:
                if self._staging.get_agent_run_local(agent_run_id) is not None:
                    raise
                archive = self.read_store(PersistenceDomain.TRACE)
                async def capture_archive():
                    records = await archive.list_model_interactions(
                        agent_run_id=agent_run_id,
                        after_model_request_seq=staged[0].model_request_seq - 1,
                        limit=len(staged),
                    )
                    load = await archive.capture_model_interactions(
                        records, include_client_requests=include_client_requests, include_content=include_content,
                    )
                    return records, load

                load = None
                if type(archive) is ModelInteractionStateStepArchive:
                    archived, load = await archive.transcript_repository.read_content(capture_archive)
                else:
                    archived = await archive.list_model_interactions(
                        agent_run_id=agent_run_id,
                        after_model_request_seq=staged[0].model_request_seq - 1,
                        limit=len(staged),
                    )
                if (
                    len(archived) != len(staged)
                    or any(
                        not isinstance(record, ModelInteractionRecord)
                        or record.agent_run_id != agent_run_id
                        or record.model_request_seq != staged_value.model_request_seq
                        for record, staged_value in zip(archived, staged, strict=True)
                    )
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "archived_interaction_identity_or_count_mismatch"},
                    )
                resolved = (await load() if load is not None else await archive.resolve_model_interactions(
                    archived, include_client_requests=include_client_requests, include_content=include_content,
                ))
                if len(resolved) != len(staged):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "interaction_resolution_count_mismatch"},
                    )
                result: list[object] = []
                for staged_value, value in zip(staged, resolved, strict=True):
                    if not isinstance(value, tuple) or len(value) != 5:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "run_persistence", "reason": "resolved_interaction_projection_shape_invalid"},
                        )
                    request, response, envelope, client_requests, stream_responses = value
                    if staged_value.stream_attempts is not None and (
                        stream_responses is None or len(stream_responses) != len(staged_value.stream_attempts)
                    ):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "run_persistence", "reason": "stream_response_attempt_count_mismatch"},
                        )
                    result.append(
                        (
                            request,
                            response
                            if staged_value.response_context is not None
                            else None,
                            envelope,
                            client_requests if staged_value.client_requests is not None else None,
                            stream_responses if staged_value.stream_attempts is not None else None,
                        )
                    )
                return result
        return await self._staging.resolve_model_interactions(
            values, include_client_requests=include_client_requests, include_content=include_content,
        )

    def read_store(self, runtime_domain: PersistenceDomain, *, durable: bool = True) -> AgentRunStore | OfficialStepReader:
        if runtime_domain is PersistenceDomain.CHECKPOINT:
            return self.checkpoint_persistence.reader
        if not durable or runtime_domain not in self._archives:
            return self._staging
        return self._archives[runtime_domain]

    async def load_loaded_model_context(
        self,
        runtime_domain: PersistenceDomain,
        owner_id: str,
    ) -> LoadedModelContext:
        if runtime_domain is PersistenceDomain.CHECKPOINT:
            return await self.checkpoint_persistence.reader.load_loaded_model_context(owner_id=owner_id)
        archive = self._archives.get(runtime_domain)
        if archive is None:
            archive = self._staging
        if isinstance(archive, (StateStepArchive, StagingAgentRunStore)):
            if isinstance(archive, StateStepArchive):
                return await archive.load_loaded_model_context(
                    owner_id=owner_id,
                )
            return await archive.load_loaded_model_context(owner_id=owner_id)
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "run_persistence", "reason": "model_context_archive_missing"},
        )

    async def resolve_transcript_message_refs(
        self,
        refs: Sequence[TranscriptMessageRef],
    ) -> tuple[LoadedContextMessage, ...]:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "context_message_reference_archive_missing"},
            )
        return await archive.resolve_transcript_message_refs(refs)










    async def materialize_conversation(self, *, agent_run_id: str, include_interrupted: bool = False) -> None:
        run = await self._staging.get_agent_run(agent_run_id=agent_run_id)
        checkpoint = await self.conversation_checkpoint(agent_run_id=agent_run_id, include_interrupted=include_interrupted)
        # A deferred continuation retains context without publishing session
        # history or enabling optional Trace/native restart capabilities.
        archive = (self._archives.get(PersistenceDomain.CONVERSATION)
                   if include_interrupted and checkpoint is not None and checkpoint.state == "interrupted"
                   else self._archive_for_run(PersistenceDomain.CONVERSATION, agent_run_id))
        if run is None or checkpoint is None or archive is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "conversation_checkpoint_archive_or_run_missing"},
            )
        if isinstance(archive, StateStepArchive):
            checkpoint = await archive.relocate_conversation_checkpoint(
                run,
                checkpoint,
            )
        await _materialize_checkpoint(archive, run, checkpoint)

    async def materialize_from_recovery(
        self, *, target: PersistenceDomain, agent_run_id: str, execution_id: str | None = None,
    ) -> None:
        """Verify the independent projection published before a durable handoff.

        A native snapshot cannot reconstruct Trace invocations or Conversation's
        compacted context. Those owners must acknowledge their own publications.
        """
        if target not in {PersistenceDomain.TRACE, PersistenceDomain.CONVERSATION}:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if target is PersistenceDomain.TRACE and execution_id is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_archive_requires_execution_identity"},
            )
        destination = self._archives.get(target)
        if destination is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "run_persistence", "reason": "destination_archive_missing"},
            )
        run = await destination.get_agent_run(agent_run_id=agent_run_id)
        checkpoint = await destination.latest_checkpoint(agent_run_id=agent_run_id)
        if run is None or checkpoint is None or checkpoint.state != "complete":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "recovery_run_or_completed_checkpoint_missing"},
            )

    def trace_buffer_failure_settled(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
    ) -> bool:
        """Whether this producer's rejected tail is isolated under its publication policy."""
        return self.trace_persistence.failed_admission_settled(
            agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
        )

    async def settle_trace_buffer_failure(
        self, agent_run_id: str, *, execution_id: str,
        producer_generation: int, error: BaseException,
    ) -> bool:
        """Settle only this producer's known rejected Trace admission."""
        return await self._settle_observation_boundary(
            self.trace_persistence.settle_failed_admission(
                agent_run_id, execution_id=execution_id,
                producer_generation=producer_generation, error=error,
            )
        )

    async def prepare_execution_terminal_seal(
        self, *, execution_id: str, agent_run_ids: Sequence[str], binding_digest: str,
        native_alias: tuple[str, NativeMessageRoot, Sequence[ModelMessage]] | None = None,
    ) -> ExecutionTerminalSealPlan:
        return await self._settle_observation_boundary(
            self._prepare_execution_terminal_seal(
                execution_id=execution_id, agent_run_ids=agent_run_ids,
                binding_digest=binding_digest, native_alias=native_alias,
            ),
            cancellation_cleanup=self.discard_execution_terminal_seal,
        )

    async def _prepare_execution_terminal_seal(
        self,
        *,
        execution_id: str,
        agent_run_ids: Sequence[str],
        binding_digest: str,
        native_alias: tuple[str, NativeMessageRoot, Sequence[ModelMessage]] | None,
    ) -> ExecutionTerminalSealPlan:
        await self._ensure_business()
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "trace_transcript_archive_missing"},
            )
        failed_agent_run_ids = tuple(
            run_id for run_id, producer in self._execution_producers.items()
            if producer[0] == execution_id and self.trace_persistence.failed_admission_settled(run_id)
        )
        ordered_agent_run_ids = tuple(sorted(dict.fromkeys((*agent_run_ids, *failed_agent_run_ids))))
        buffered_projections: dict[str, CapturedExecutionProjection | None] = {}
        for agent_run_id in ordered_agent_run_ids:
            producer_generation = self._execution_producers.get(agent_run_id, (None, None))[1]
            if self.trace_persistence.terminal_buffered(agent_run_id):
                buffered_projections[agent_run_id] = await self.trace_persistence.prepare_terminal_payload(
                    agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
                )
            elif self.trace_persistence.failed_admission_settled(
                agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
            ):
                continue
            else:
                await self.trace_persistence.stop(
                    agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
                )
        if not ordered_agent_run_ids:
            _logger.info(
                "execution terminal seal prepared: execution=%s runs=0",
                execution_id,
            )
            return ExecutionTerminalSealPlan(
                execution_id,
                binding_digest,
                (),
                (),
            )
        captured: list[tuple[_LocalExecutionTerminalSeal, ExecutionProjectionBatch]] = []
        installed: list[str] = []
        terminal_attempt_token = uuid4().hex
        try:
            for agent_run_id in ordered_agent_run_ids:
                while True:
                    archive_run: AgentRunRecord | None = None
                    captured_seal: _LocalExecutionTerminalSeal | None = None
                    needs_archive_run = False
                    async with self._history_lock.hold(agent_run_id):
                        existing = self._durability_flights.get(agent_run_id)
                        if existing is not None:
                            completion = existing.completion
                        else:
                            seal = self._terminal_seals.get(agent_run_id)
                            if seal is None:
                                seal = _LocalExecutionTerminalSeal(
                                    execution_id,
                                    terminal_attempt_token,
                                )
                                self._terminal_seals[agent_run_id] = seal
                                self._install_durability_flight_locked(
                                    agent_run_id,
                                    _AgentRunDurabilityKind.TERMINAL,
                                    token=terminal_attempt_token,
                                )
                                installed.append(agent_run_id)
                            elif seal.execution_id != execution_id or seal.token != terminal_attempt_token:
                                raise AIError(ErrorCode.STORAGE_CONFLICT)
                            captured_seal = seal
                            run = self._staging.get_agent_run_local(agent_run_id)
                            buffered = buffered_projections.get(agent_run_id)
                            if buffered is not None:
                                captured.append((seal, ExecutionProjectionBatch(
                                    buffered.run, buffered.events, buffered.checkpoints,
                                    buffered.base_event_offset, buffered.base_checkpoint_offset,
                                    buffered.target_event_offset, buffered.target_checkpoint_offset,
                                    buffered.base_message_index, buffered.target_message_index,
                                    buffered.interactions, buffered.base_interaction_offset,
                                    buffered.target_interaction_offset, buffered.transcript,
                                    buffered.payloads, buffered.local_messages,
                                )))
                                break
                            if (run is None or agent_run_id in buffered_projections
                                    or self.trace_persistence.failed_admission_settled(agent_run_id)):
                                needs_archive_run = True
                            else:
                                projection = self._capture_projection_checkpoint_locked(agent_run_id)
                                captured.append((seal, projection))
                                break
                    if needs_archive_run:
                        archive_run = await archive.get_agent_run(agent_run_id=agent_run_id)
                        if archive_run is None:
                            if self.trace_persistence.failed_admission_settled(agent_run_id):
                                # No Trace packet was admitted. The execution control
                                # seal must not manufacture a run from the rejected tail.
                                break
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "run_persistence", "reason": "terminal_archive_run_missing"},
                            )
                        if captured_seal is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "run_persistence", "reason": "terminal_capture_seal_missing"},
                            )
                        captured.append(
                            (
                                captured_seal,
                                ExecutionProjectionBatch(
                                    archive_run,
                                    (),
                                    (),
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    (),
                                    0,
                                    0,
                                ),
                            )
                        )
                        break
                    await asyncio.shield(completion)
            prepared: list[PreparedExecutionProjection] = []
            durable_heads, preparations = await archive.capture_terminal_projection_preparations(
                tuple(projection for _seal, projection in captured),
                **({} if native_alias is None else {"native_alias": native_alias}),
            )
            for (_seal, projection), prepare in zip(captured, preparations, strict=True):
                projection = replace(projection, run=self._canonical_trace_run(projection.run))
                durable_head = durable_heads.get(projection.run.agent_run_id)
                if durable_head is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "terminal_durable_head_missing"},
                    )
                batch, observation, interaction_archive = await prepare(projection.run)
                local_base = 0
                local_count = (projection.target_message_index if projection.transcript is not None
                               else batch.target_transcript_message_count)
                payloads = dict(projection.payloads)
                prepared.append(
                    PreparedExecutionProjection(
                        projection.run,
                        projection.events,
                        batch.checkpoints,
                        projection.base_event_offset,
                        projection.base_checkpoint_offset,
                        durable_head.event_count
                        + projection.target_event_offset
                        - projection.base_event_offset,
                        durable_head.checkpoint_count
                        + projection.target_checkpoint_offset
                        - projection.base_checkpoint_offset,
                        batch.target_transcript_message_count,
                        "empty"
                        if not batch.checkpoints
                        and durable_head.projection_digest == "empty"
                        else (
                            batch.checkpoints[-1].projection.digest
                            if batch.checkpoints
                            else durable_head.projection_digest
                        ),
                        tuple(
                            await archive.prepare_interactions(
                                projection.run,
                                projection.interactions,
                                payloads.__getitem__,
                                local_message_base=local_base,
                                local_message_count=local_count,
                                local_messages=projection.local_messages,
                                prepared=interaction_archive,
                                **({"baseline": batch.checkpoints[-1].projection}
                                   if batch.checkpoints and type(archive).prepare_interactions is StateStepArchive.prepare_interactions
                                   else {}),
                            )
                        ),
                        durable_head.interaction_count
                        ,
                        max(durable_head.interaction_count, projection.target_interaction_offset),
                        observation,
                        self._execution_producers.get(projection.run.agent_run_id, (None, None))[1],
                        interaction_archive,
                    )
                )
            for index, value in enumerate(prepared):
                checkpoint_values, observation, content_write = archive.combine_projection_archives(
                    value.checkpoints, value.observation, value.archive,
                )
                prepared[index] = replace(value, checkpoints=checkpoint_values,
                                          observation=observation, archive=content_write)
            plan = ExecutionTerminalSealPlan(
                execution_id,
                binding_digest,
                tuple(prepared),
                tuple(
                    (agent_run_id, terminal_attempt_token)
                    for agent_run_id in installed
                ),
                terminal_attempt_token,
            )
            _logger.info(
                "execution terminal seal prepared: execution=%s runs=%s",
                execution_id,
                len(plan.projections),
            )
            return plan
        except BaseException:
            for agent_run_id in installed:
                await self._release_terminal_seal_if_owned(
                    agent_run_id,
                    execution_id=execution_id,
                    token=terminal_attempt_token,
                )
            raise

    async def capture_attached_trace_suffix(
        self, plan: ExecutionTerminalSealPlan, *, execution_id: str, agent_run_id: str,
        producer_generation: int, approved_prefix: Sequence[ModelMessage],
        result_messages: Sequence[ModelMessage], native_alias: NativeMessageRoot | None = None,
    ) -> NativeMessageRoot:
        """Prove a clipped Graph suffix from this exact owned Trace terminal seal."""
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "graph_suffix_trace_archive_missing"},
            )
        matches = tuple(value for value in plan.projections if value.run.agent_run_id == agent_run_id)
        seal = self._terminal_seals.get(agent_run_id)
        if (plan.execution_id != execution_id or len(matches) != 1 or seal is None
                or seal.execution_id != execution_id or seal.token != plan.terminal_attempt_token
                or plan.token_for(agent_run_id) != seal.token
                or self._execution_producers.get(agent_run_id) != (execution_id, producer_generation)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        projection = matches[0]
        messages = tuple(result_messages)
        start, end = len(approved_prefix), len(messages)
        if (projection.producer_generation != producer_generation or start >= end
                or messages[:start] != tuple(approved_prefix)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_suffix_generation_or_prefix_mismatch"},
            )
        observation = projection.observation
        traced_count = (projection.target_transcript_message_count if observation is None
                        else observation.target_message_count)
        if native_alias is not None and native_alias.count != end:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_suffix_native_alias_count_mismatch"},
            )
        if traced_count == end - start and start:
            # Trace can start at the first request made by this run, whereas
            # the Step checkpoint also includes its accepted conversation prefix.
            if native_alias is not None:
                native_alias = native_alias.slice(start, end)
            messages = messages[start:]
            start, end = 0, len(messages)
        retained_end = end if observation is None else observation.base_message_count
        if (traced_count != end or observation is not None and (
            observation.owner_id != agent_run_id or not 0 <= retained_end <= end
        )):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_suffix_retained_bounds_mismatch"},
            )

        retained = await archive.transcript_repository.capture_raw_native_range(
            agent_run_id, start=0, end=retained_end,
        )
        roots = []
        alias_matches = native_alias is not None
        cursor = 0
        for root, body in retained:
            next_cursor = cursor + root.count
            if tuple(body) != messages[cursor:next_cursor]:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "trace_suffix_retained_messages_mismatch"},
                )
            if next_cursor > start:
                clipped = root.slice(max(start - cursor, 0), root.count)
                if native_alias is not None and clipped != native_alias.slice(max(start, cursor), next_cursor):
                    alias_matches = False
                roots.append(clipped)
            cursor = next_cursor
        if cursor != retained_end:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_suffix_retained_range_incomplete"},
            )

        if observation is not None:
            for chunk in observation.chunks:
                next_cursor = cursor + chunk.message_count
                if (chunk.owner_id != agent_run_id or chunk.origin is not TranscriptOrigin.RAW
                        or chunk.first_message_index != cursor or not 0 < chunk.message_count
                        or next_cursor > end or not isinstance(chunk.content, NativeMessageRoot)
                        or chunk.content.count != chunk.message_count
                        or MessageArchive().snapshot(messages[cursor:next_cursor]).encoded_digest()
                           != (chunk.raw_digest, chunk.raw_size)):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "trace_suffix_chunk_content_mismatch"},
                    )
                if next_cursor > start:
                    clipped = chunk.content.slice(max(start - cursor, 0), chunk.message_count)
                    if native_alias is not None and clipped != native_alias.slice(max(start, cursor), next_cursor):
                        alias_matches = False
                    roots.append(clipped)
                cursor = next_cursor
        if cursor != end or not roots or any(
            (root.group_id, root.store_key) != (roots[0].group_id, roots[0].store_key) for root in roots
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "trace_suffix_native_roots_inconsistent"},
            )
        if native_alias is not None and alias_matches:
            return native_alias.slice(start, end)
        # The grouped terminal verifies ordered physical leaf identity when
        # previously retained Trace chunks use a different sequence shape.
        return replace(roots[0], slices=tuple(part for root in roots for part in root.slices))

    async def finalize_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "checkpoint_trace_archive_missing"},
            )
        projections = {value.run.agent_run_id: value for value in plan.projections}
        for agent_run_id, _token in plan.seal_tokens:
            await self._settle_committed_terminal_projection(
                plan, projections.get(agent_run_id), agent_run_id=agent_run_id,
                require_owned=True,
            )
        _logger.info(
            "execution terminal seal finalized: execution=%s runs=%s",
            plan.execution_id,
            len(plan.projections),
        )

    async def reconcile_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None:
        projections = {value.run.agent_run_id: value for value in plan.projections}
        for agent_run_id, _token in plan.seal_tokens:
            await self._settle_committed_terminal_projection(
                plan, projections.get(agent_run_id), agent_run_id=agent_run_id,
                require_owned=False,
            )
        _logger.warning(
            "execution terminal seal reconciled after local finalization failure: "
            "execution=%s runs=%s",
            plan.execution_id,
            len(plan.projections),
        )

    async def _settle_committed_terminal_projection(
        self,
        plan: ExecutionTerminalSealPlan,
        projection: PreparedExecutionProjection | None,
        *,
        agent_run_id: str,
        require_owned: bool,
    ) -> None:
        if projection is not None:
            self._confirm_native_event_projection(projection.events)
        token = plan.token_for(agent_run_id)
        completion: asyncio.Future[None] | None = None
        async with self._history_lock.hold(agent_run_id):
            seal = self._terminal_seals.get(agent_run_id)
            flight = self._durability_flights.get(agent_run_id)
            if require_owned and (seal is None or flight is None):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "owned_terminal_seal_or_flight_missing"},
                )
            if (seal is None) != (flight is None):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "terminal_seal_and_flight_disagree"},
                )
            if seal is not None and (
                seal.execution_id != plan.execution_id
                or seal.token != token
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if flight is not None and (
                flight.kind is not _AgentRunDurabilityKind.TERMINAL
                or flight.token != token
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if flight is not None:
                del self._durability_flights[agent_run_id]
                completion = flight.completion
            if seal is not None:
                del self._terminal_seals[agent_run_id]
            if projection is not None:
                offset = self.trace_persistence.offsets.setdefault(
                    agent_run_id,
                    _ProjectionOffset(),
                )
                offset.events = max(offset.events, projection.target_event_offset)
                offset.checkpoints = max(offset.checkpoints, projection.target_checkpoint_offset)
                offset.transcript_messages = max(
                    offset.transcript_messages,
                    projection.target_transcript_message_count,
                )
                offset.interactions = max(
                    offset.interactions,
                    projection.target_interaction_offset,
                )
            if self.trace_persistence.terminal_buffered(agent_run_id):
                self.trace_persistence.confirm_terminal_payload(agent_run_id, execution_id=plan.execution_id)
            self.trace_persistence.confirm_failed_admission_terminal(
                agent_run_id, execution_id=plan.execution_id,
            )
            self.trace_persistence.dirty.discard(agent_run_id)
            self._trim_checkpoint_staging_locked(agent_run_id)
        self._publish_model_interaction_change(agent_run_id)
        if completion is not None and not completion.done():
            completion.set_result(None)

    async def discard_execution_terminal_seal(
        self,
        plan: ExecutionTerminalSealPlan,
    ) -> None:
        for agent_run_id, _token in plan.seal_tokens:
            await self._release_terminal_seal_if_owned(
                agent_run_id,
                execution_id=plan.execution_id,
                token=plan.token_for(agent_run_id),
            )

    async def _release_terminal_seal_if_owned(
        self,
        agent_run_id: str,
        *,
        execution_id: str,
        token: str,
    ) -> None:
        """Release one run's terminal seal only when this attempt owns it."""
        completion: asyncio.Future[None] | None = None
        async with self._history_lock.hold(agent_run_id):
            seal = self._terminal_seals.get(agent_run_id)
            if seal is None:
                return
            if seal.execution_id != execution_id or seal.token != token:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            flight = self._durability_flights.get(agent_run_id)
            if flight is not None:
                if (
                    flight.kind is not _AgentRunDurabilityKind.TERMINAL
                    or flight.token != token
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                del self._durability_flights[agent_run_id]
                completion = flight.completion
            del self._terminal_seals[agent_run_id]
        if completion is not None and not completion.done():
            completion.set_result(None)

    def _trim_checkpoint_staging_locked(self, agent_run_id: str) -> None:
        frontier = self._staging.checkpoint_count_local(agent_run_id)
        if self._archive_for_run(PersistenceDomain.TRACE, agent_run_id) is not None:
            frontier = min(frontier, self.trace_persistence.offsets.get(agent_run_id, _ProjectionOffset()).checkpoints)
        self._staging.trim_checkpoints_local(agent_run_id, checkpoint_offset=frontier)

    def _capture_projection_checkpoint_locked(
        self,
        agent_run_id: str,
    ) -> ExecutionProjectionBatch:
        offset = self.trace_persistence.offsets.setdefault(agent_run_id, _ProjectionOffset())
        projection = self._staging.capture_projection_local(agent_run_id, offset)
        if projection is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "projection_checkpoint_capture_missing"},
            )
        return projection

    def _ensure_run_mutable(self, agent_run_id: str) -> None:
        if agent_run_id in self._terminal_seals:
            raise AIError(ErrorCode.STORAGE_CONFLICT)

    async def capture_agent_run_checkpoint_payload(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        include_interrupted: bool = False,
    ) -> bytes | None:
        """Capture only an official snapshot reference for terminal admission."""
        await self._ensure_business()
        async with self._history_lock.hold(agent_run_id):
            self._ensure_run_mutable(agent_run_id)
            if (self._execution_producers.get(agent_run_id) != (execution_id, producer_generation)
                    or self.trace_persistence.failed_admission_settled(agent_run_id)):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if not self.execution_persistence(agent_run_id)[1]:
                run = self._staging.get_agent_run_local(agent_run_id)
                if run is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "captured_checkpoint_run_missing"},
                    )
                checkpoint = self._staging.latest_checkpoint_local(agent_run_id, include_interrupted=include_interrupted)
                checkpoints = () if checkpoint is None else (checkpoint,)
                return encode_projection_payload(CapturedExecutionProjection(
                    run, (), checkpoints, 0, 0, 0, len(checkpoints), (), 0, 0,
                    None, 0, 0, producer_generation, (), (),
                ))
            snapshot = await self.checkpoint_persistence.reader.latest_snapshot(
                run_id=agent_run_id, include_interrupted=include_interrupted,
            )
            if snapshot is None:
                return None
            return canonical_json_bytes({
                "format": "step-snapshot-reference", "run_id": agent_run_id,
                "producer_generation": producer_generation,
                "snapshot_key": snapshot.idempotency_key, "snapshot_state": snapshot.state,
            })

    async def decode_agent_run_checkpoint_payload(
        self, content: bytes, *, agent_run_id: str, producer_generation: int,
    ) -> tuple[AgentRunRecord, AgentRunCheckpoint | None]:
        """Resolve a captured reference against its sole official snapshot owner."""
        if not self.execution_persistence(agent_run_id)[1]:
            projection = decode_projection_payload(content)
            if (projection.run.agent_run_id != agent_run_id
                    or projection.producer_generation != producer_generation
                    or projection.events or projection.interactions or projection.payloads or projection.local_messages
                    or projection.transcript is not None or len(projection.checkpoints) > 1
                    or (projection.base_event_offset, projection.target_event_offset,
                        projection.base_checkpoint_offset, projection.base_interaction_offset,
                        projection.target_interaction_offset, projection.base_message_index,
                        projection.target_message_index) != (0, 0, 0, 0, 0, 0, 0)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "checkpoint_projection_identity_or_shape_mismatch"},
                )
            return projection.run, None if not projection.checkpoints else projection.checkpoints[0]
        try:
            captured = json.loads(content)
            if (not isinstance(captured, dict) or set(captured) != {
                "format", "run_id", "producer_generation", "snapshot_key", "snapshot_state",
            } or captured["format"] != "step-snapshot-reference"
                    or captured["run_id"] != agent_run_id
                    or type(captured["producer_generation"]) is not int
                    or captured["producer_generation"] != producer_generation):
                raise ValueError("invalid snapshot reference")
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "checkpoint_capture_decode_failed"},
            ) from error
        reader = self.checkpoint_persistence.reader
        run = await reader.get_agent_run(agent_run_id=agent_run_id)
        # A terminal reference verifies native context/state, never demands a
        # raw transcript. Conversation has already selected its own observations.
        checkpoint = await reader.latest_checkpoint(
            agent_run_id=agent_run_id, include_interrupted=captured["snapshot_state"] == "interrupted",
            include_transcript=False,
        )
        if (run is None or captured["snapshot_key"] != (None if checkpoint is None else checkpoint.idempotency_key)
                or captured["snapshot_state"] != (None if checkpoint is None else checkpoint.state)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "run_persistence", "reason": "checkpoint_capture_snapshot_metadata_mismatch"},
            )
        return run, checkpoint

    async def capture_buffered_execution_projection(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int | None,
    ) -> bytes | None:
        """Freeze buffer data without materializing objects or installing a source flight."""
        await self._ensure_business()
        async with self._history_lock.hold(agent_run_id):
            self._ensure_run_mutable(agent_run_id)
            producer = self._execution_producers.get(agent_run_id)
            if producer is not None and producer != (execution_id, producer_generation):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if agent_run_id not in self.trace_persistence.dirty:
                return None
            projection = self._capture_projection_checkpoint_locked(agent_run_id)
            return encode_projection_payload(CapturedExecutionProjection(
                projection.run, projection.events, projection.checkpoints,
                projection.base_event_offset, projection.base_checkpoint_offset,
                projection.target_event_offset, projection.target_checkpoint_offset,
                projection.interactions, projection.base_interaction_offset, projection.target_interaction_offset,
                projection.transcript, projection.base_message_index, projection.target_message_index,
                producer_generation, projection.payloads, projection.local_messages,
            ))

    async def publish_buffered_execution_projection(
        self, captured: CapturedExecutionProjection, *, execution_id: str,
    ) -> None:
        """Publish only a buffer-read snapshot, rebased against confirmed source coverage."""
        await self._ensure_business()
        agent_run_id = captured.run.agent_run_id
        while True:
            async with self._history_lock.hold(agent_run_id):
                existing = self._durability_flights.get(agent_run_id)
                if existing is not None:
                    completion = existing.completion
                else:
                    self._ensure_run_mutable(agent_run_id)
                    offset = self.trace_persistence.offsets.setdefault(agent_run_id, _ProjectionOffset())
                    if (not captured.base_event_offset <= offset.events <= captured.target_event_offset
                            or not captured.base_checkpoint_offset <= offset.checkpoints <= captured.target_checkpoint_offset
                            or not captured.base_interaction_offset <= offset.interactions <= captured.target_interaction_offset
                            or not captured.base_message_index <= offset.transcript_messages <= captured.target_message_index):
                        raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "Trace buffer source frontier is inconsistent")
                    # Admission can overlap an earlier fixed source prefix. Drop only
                    # its known-confirmed range, never fill this snapshot from staging.
                    transcript = captured.transcript
                    if transcript is not None:
                        transcript = replace(transcript, messages=tuple(transcript.messages)[
                            offset.transcript_messages - captured.base_message_index:
                        ])
                    captured = replace(
                        captured,
                        events=captured.events[offset.events - captured.base_event_offset:],
                        checkpoints=tuple(captured.checkpoints)[offset.checkpoints - captured.base_checkpoint_offset:],
                        base_event_offset=offset.events, base_checkpoint_offset=offset.checkpoints,
                        base_interaction_offset=offset.interactions,
                        transcript=transcript, base_message_index=offset.transcript_messages,
                    )
                    flight = self._install_durability_flight_locked(agent_run_id, _AgentRunDurabilityKind.PROJECTION)
                    break
            await asyncio.shield(completion)
        await self.commit_captured_execution_projection(captured, flight, execution_id=execution_id)

    async def capture_execution_projection(
        self,
        agent_run_id: str,
    ) -> "tuple[CapturedExecutionProjection, _AgentRunProjectionFlight] | None":
        """CAPTURE: checkpoint staged state under the run lock with no durable I/O."""
        await self._ensure_business()
        while True:
            completion: asyncio.Future[None] | None = None
            async with self._history_lock.hold(agent_run_id):
                existing = self._durability_flights.get(agent_run_id)
                if existing is not None:
                    completion = existing.completion
                else:
                    self._ensure_run_mutable(agent_run_id)
                    if agent_run_id not in self.trace_persistence.dirty:
                        return None
                    offset = self.trace_persistence.offsets.setdefault(
                        agent_run_id,
                        _ProjectionOffset(),
                    )
                    projection = self._staging.capture_projection_local(
                        agent_run_id,
                        offset,
                    )
                    if projection is None:
                        return None
                    flight = self._install_durability_flight_locked(
                        agent_run_id,
                        _AgentRunDurabilityKind.PROJECTION,
                    )
                    captured = CapturedExecutionProjection(
                        projection.run,
                        projection.events,
                        projection.checkpoints,
                        projection.base_event_offset,
                        projection.base_checkpoint_offset,
                        projection.target_event_offset,
                        projection.target_checkpoint_offset,
                        projection.interactions,
                        projection.base_interaction_offset,
                        projection.target_interaction_offset,
                        projection.transcript,
                        projection.base_message_index,
                        projection.target_message_index,
                        self._execution_producers.get(agent_run_id, (None, None))[1],
                        projection.payloads,
                        projection.local_messages,
                    )
                    _logger.debug(
                        "projection flight captured: agent_run=%s token=%s "
                        "events=%s checkpoints=%s",
                        agent_run_id,
                        flight.token,
                        len(captured.events),
                        len(captured.checkpoints),
                    )
                    return captured, flight
            await asyncio.shield(completion)

    async def wait_projection_flight(self, agent_run_id: str) -> None:
        """Wait for an active flight without holding the run lock."""
        await self._ensure_business()
        while True:
            async with self._history_lock.hold(agent_run_id):
                existing = self._durability_flights.get(agent_run_id)
                if existing is None:
                    return
                completion = existing.completion
            await asyncio.shield(completion)

    async def abandon_execution_projection(
        self,
        flight: _AgentRunProjectionFlight,
    ) -> None:
        """Remove a flight after a definitely-not-committed outcome."""
        async with self._history_lock.hold(flight.agent_run_id):
            if self._durability_flights.get(flight.agent_run_id) is not flight:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            del self._durability_flights[flight.agent_run_id]
        if not flight.completion.done():
            flight.completion.set_result(None)
        _logger.info(
            "projection flight abandoned: agent_run=%s token=%s",
            flight.agent_run_id,
            flight.token,
        )

    async def finalize_execution_projection(
        self,
        flight: _AgentRunProjectionFlight,
        captured: CapturedExecutionProjection,
        *,
        target_transcript_message_count: int | None = None,
        request_projection: ContextProjection | None = None,
        confirmed_interactions: tuple[ModelInteractionRecord, ...] = (),
        confirmed_interaction_producer: tuple[str, int] | None = None,
    ) -> None:
        """FINALIZE: advance offsets and clear dirty state after durable success."""
        self._confirm_native_event_projection(captured.events)
        async with self._history_lock.hold(flight.agent_run_id):
            if self._durability_flights.get(flight.agent_run_id) is not flight:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            del self._durability_flights[flight.agent_run_id]
            offset = self.trace_persistence.offsets.setdefault(
                flight.agent_run_id,
                _ProjectionOffset(),
            )
            if request_projection is not None:
                offset.request_projection = request_projection
            if (confirmed_interaction_producer is not None
                    and self._execution_producers.get(flight.agent_run_id) == confirmed_interaction_producer):
                offset.confirmed_interactions = confirmed_interactions
                offset.confirmed_interaction_producer = confirmed_interaction_producer
            else:
                offset.confirmed_interactions = ()
                offset.confirmed_interaction_producer = None
            offset.events = max(offset.events, captured.target_event_offset)
            offset.checkpoints = max(offset.checkpoints, captured.target_checkpoint_offset)
            offset.interactions = max(
                offset.interactions,
                captured.target_interaction_offset,
            )
            self._staging.acknowledge_interactions_local(
                flight.agent_run_id, captured.interactions,
            )
            if target_transcript_message_count is not None:
                offset.transcript_messages = max(
                    offset.transcript_messages,
                    target_transcript_message_count,
                )
            self._trim_checkpoint_staging_locked(flight.agent_run_id)
            remaining = self._staging.capture_projection_local(flight.agent_run_id, offset)
            pending_changed = (
                remaining is not None and remaining.transcript is not None
                and (captured.transcript is None
                     or remaining.transcript.pending != captured.transcript.pending
                     or remaining.transcript.pending_keys != captured.transcript.pending_keys)
            )
            if remaining is not None and (
                remaining.events or remaining.checkpoints or remaining.interactions
                or remaining.transcript is not None and remaining.transcript.messages
                or pending_changed
            ):
                self.trace_persistence.dirty.add(flight.agent_run_id)
            else:
                self.trace_persistence.dirty.discard(flight.agent_run_id)
                if offset.observation_task is None:
                    offset.observation_execution_id = None
                    offset.observation_producer_generation = None
        # The first publication also makes the run available to metadata readers.
        # Later event/transcript-only commits do not change their captured view.
        if captured.interactions or not any((
            captured.base_event_offset, captured.base_checkpoint_offset,
            captured.base_interaction_offset, captured.base_message_index,
        )):
            self._publish_model_interaction_change(flight.agent_run_id)
        if not flight.completion.done():
            flight.completion.set_result(None)
        _logger.debug(
            "projection flight finalized: agent_run=%s token=%s events=%s checkpoints=%s",
            flight.agent_run_id,
            flight.token,
            captured.target_event_offset,
            captured.target_checkpoint_offset,
        )

    async def commit_captured_execution_projection(
        self,
        captured: CapturedExecutionProjection,
        flight: _AgentRunProjectionFlight,
        *,
        execution_id: str,
        write: Callable[[StateGroupTransaction, Callable[[StepWriteReceipt | None], Awaitable[None]]], Awaitable[None]] | None = None,
        readback_write: Callable[[], Awaitable[CommitObservation[None]]] | None = None,
        stores: Sequence[StateStore] = (),
    ) -> None:
        """PREPARE + DURABLE COMMIT without the run lock, then FINALIZE."""
        if (write is None) != (readback_write is None):
            await self.abandon_execution_projection(flight)
            raise ValueError("joint publication requires both write and readback")
        delegated = False
        try:
            async with self.native_event_publication(captured.run.agent_run_id):
                captured = replace(captured, run=self._canonical_trace_run(captured.run))
                delegated = True
                await self._commit_captured_execution_projection(
                    captured, flight, execution_id=execution_id, write=write,
                    readback_write=readback_write, stores=stores,
                )
        except BaseException:
            if not delegated:
                await self.abandon_execution_projection(flight)
            raise

    async def _commit_captured_execution_projection(
        self, captured: CapturedExecutionProjection, flight: _AgentRunProjectionFlight, *, execution_id: str,
        write: Callable[[StateGroupTransaction, Callable[[StepWriteReceipt | None], Awaitable[None]]], Awaitable[None]] | None = None,
        readback_write: Callable[[], Awaitable[CommitObservation[None]]] | None = None,
        stores: Sequence[StateStore] = (),
    ) -> None:
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            if write is not None:
                await self.abandon_execution_projection(flight)
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            if not isinstance(archive, _StepArchiveBatch):
                await self.abandon_execution_projection(flight)
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

            async def operation() -> None:
                await _sync_projection(
                    archive,
                    captured.run,
                    captured.events,
                    captured.checkpoints,
                    captured.interactions,
                    execution_id=execution_id,
                )

            async def readback() -> CommitObservation[None]:
                try:
                    stored_run = await archive.get_agent_run(agent_run_id=captured.run.agent_run_id)
                    stored_events = await archive.list_events(
                        agent_run_id=captured.run.agent_run_id
                    )
                    stored_checkpoint = await archive.latest_checkpoint(
                        agent_run_id=captured.run.agent_run_id,
                        include_interrupted=True,
                    )
                    stored_interactions = await archive.list_model_interactions(
                        agent_run_id=captured.run.agent_run_id
                    )
                except AIError as error:
                    return CommitObservation(DurableCommitState.UNRESOLVED, error=error)
                if stored_run != captured.run:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if captured.events and tuple(stored_events[-len(captured.events) :]) != captured.events:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if captured.checkpoints and stored_checkpoint != captured.checkpoints[-1]:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if captured.interactions and tuple(
                    stored_interactions[-len(captured.interactions) :]
                ) != tuple(captured.interactions):
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                return CommitObservation(DurableCommitState.COMMITTED)

            result = await run_durable_commit(
                operation,
                readback,
                background_tasks=self._background_tasks,
            )
            if result.state is DurableCommitState.COMMITTED:
                await self.finalize_execution_projection(flight, captured)
                if result.cancelled:
                    raise asyncio.CancelledError
                return
            if result.state is DurableCommitState.NOT_COMMITTED:
                await self.abandon_execution_projection(flight)
                if result.error is not None:
                    raise result.error
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
                await self._fence_durability_flight(
                    flight,
                    AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        "projection commit left partial durable state",
                    ),
                )
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    "projection commit left partial durable state",
                ) from result.error
            _logger.error(
                "projection commit unresolved; flight retained: agent_run=%s token=%s",
                flight.agent_run_id,
                flight.token,
            )
            unknown = AIError(
                ErrorCode.STORAGE_COMMIT_UNKNOWN,
                "projection commit outcome is unresolved",
            )
            await self._fence_durability_flight(flight, unknown)
            raise unknown from result.error
        if write is None and not captured.events and not captured.checkpoints and not captured.interactions and captured.transcript is None:
            await self.finalize_execution_projection(flight, captured)
            return
        started = monotonic()
        try:
            offset = self.trace_persistence.offsets.get(captured.run.agent_run_id, _ProjectionOffset())
            confirmed_interactions = (offset.confirmed_interactions
                if captured.producer_generation is not None
                and offset.confirmed_interaction_producer == (execution_id, captured.producer_generation) else ())
            # Consume the preparation baseline; any failed/unknown publication
            # leaves no retained hint for the next attempt.
            offset.confirmed_interactions = ()
            source = offset.graph_step_source
            resumed = offset.graph_resumed_source
            if (resumed is not None and captured.transcript is not None
                    and captured.base_message_index < resumed[1].count):
                left = captured.base_message_index
                count = min(len(captured.transcript.messages), resumed[1].count - left)
                if (resumed[0] != captured.producer_generation or not isinstance(archive, StateStepArchive)
                        or not isinstance(self.step_store, SqlStepStore)):
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                digest, size = resumed[2].encoded_digest()
                if (not self.step_store.can_reuse_message_root(resumed[1], raw_digest=digest, raw_size=size)
                        or MessageArchive().snapshot(captured.transcript.messages[:count]).encoded_digest()
                        != resumed[2][left:left + count].encoded_digest()):
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"phase": "run_persistence", "reason": "resumed_transcript_prefix_not_reusable"},
                    )
                # Carry the old exact scope through any overlap; only this
                # attempt's tail may go through ordinary native preparation.
                source = resumed
            native_alias = (source[1:] if source is not None and source[0] == captured.producer_generation
                            and isinstance(archive, StateStepArchive) and captured.transcript is not None
                            and captured.base_message_index < source[1].count else None)
            prepared, observation, interactions, interaction_archive, durable_head = await archive.prepare_captured_projection(
                captured, baseline=offset.request_projection,
                confirmed_interactions=confirmed_interactions,
                **({} if native_alias is None else {"native_alias": native_alias}),
            )
            expected_head = ExecutionRunSealHead(
                captured.run.agent_run_id,
                durable_head.event_count + len(captured.events),
                durable_head.checkpoint_count + len(prepared.checkpoints),
                prepared.target_transcript_message_count,
                prepared.checkpoints[-1].projection.digest if prepared.checkpoints else durable_head.projection_digest,
                max(durable_head.interaction_count, captured.target_interaction_offset),
            )
        except BaseException:
            await self.abandon_execution_projection(flight)
            raise

        confirmation = self._projection_confirmations.get(captured.run.agent_run_id) if write is None else None
        projection_receipt = None

        async def operation() -> ExecutionRunSealHead:
            async def commit(group: StateGroupTransaction) -> ExecutionRunSealHead:
                async def publish_projection(native_receipt: StepWriteReceipt | None) -> None:
                    await archive.sync_prepared_projection(
                        captured.run, events=captured.events, checkpoints=prepared.checkpoints,
                        interactions=interactions, observation=observation,
                        producer_generation=captured.producer_generation, execution_id=execution_id,
                        archive=interaction_archive, native_receipt=native_receipt,
                    )
                nonlocal projection_receipt
                projection_receipt = None
                repository = self._execution_repository
                if write is None:
                    core = None
                    before = None
                    if (confirmation is not None and execution_id is not None
                            and type(repository) is ExecutionRepositoryImpl
                            and repository.state_store in archive.transaction_stores
                            and repository.state_store.storage_group is archive.state_store.storage_group):
                        core = group.transaction(repository.state_store)
                        key = repository.execution_record_key(execution_id)
                        before = await core.get_record(key)
                    await publish_projection(None)
                    if before is not None:
                        after = await core.get_record(key)
                        if (after is not None and after.storage_revision > before.storage_revision
                                and replace(after, storage_revision=before.storage_revision) == before):
                            projection_receipt = repository.state_store, before, after
                else:
                    await write(group, publish_projection)
                head = await archive.execution_history_head_record(captured.run.agent_run_id)
                if (
                    head.event_count != expected_head.event_count
                    or head.checkpoint_count != expected_head.checkpoint_count
                    or head.transcript_message_count != expected_head.transcript_message_count
                    or head.interaction_count != expected_head.interaction_count
                    or prepared.checkpoints and head.projection_digest != expected_head.projection_digest
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                return head

            return await archive.state_store.storage_group.mutate(
                tuple(dict.fromkeys((*archive.transaction_stores, *stores))), commit,
            )

        async def readback() -> CommitObservation[ExecutionRunSealHead]:
            try:
                if readback_write is not None:
                    joined = await readback_write()
                    if joined.state is not DurableCommitState.COMMITTED:
                        return CommitObservation(joined.state, error=joined.error)
                head = await archive.execution_history_head_record(
                    captured.run.agent_run_id
                )
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(DurableCommitState.UNRESOLVED, error=error)
            if head.event_count < expected_head.event_count:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if head.checkpoint_count < expected_head.checkpoint_count:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if head.transcript_message_count < expected_head.transcript_message_count:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if head.interaction_count < expected_head.interaction_count:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if captured.events:
                observed_events = await archive.list_event_range(
                    agent_run_id=captured.run.agent_run_id,
                    start=durable_head.event_count,
                    end=expected_head.event_count, verify_native_source=True,
                )
                if tuple(observed_events) != captured.events:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if not await archive.verify_checkpoint_range(
                agent_run_id=captured.run.agent_run_id,
                after_sequence=durable_head.checkpoint_count,
                checkpoints=prepared.checkpoints,
            ):
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if interactions:
                try:
                    for expected in interactions:
                        observed = await archive.list_model_interactions(
                            agent_run_id=captured.run.agent_run_id,
                            after_model_request_seq=expected.model_request_seq - 1,
                            limit=1,
                        )
                        if not observed or not isinstance(observed[0], ModelInteractionRecord):
                            return CommitObservation(DurableCommitState.NOT_COMMITTED)
                        expected.validate_successor(observed[0])
                except AIError as error:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED, error=error)
            if observation is not None and not await archive.transcript_repository.verify_observation(observation):
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if prepared.checkpoints and head.checkpoint_count == expected_head.checkpoint_count and head.projection_digest != expected_head.projection_digest:
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "run_persistence", "reason": "checkpoint_readback_projection_digest_mismatch"},
                    ),
                )
            return CommitObservation(
                DurableCommitState.COMMITTED,
                value=ExecutionRunSealHead(
                    captured.run.agent_run_id,
                    head.event_count,
                    head.checkpoint_count,
                    head.transcript_message_count,
                    head.projection_digest,
                    head.interaction_count,
                ),
            )

        result = await run_durable_commit(
            operation,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            if result.value is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "execution_projection_commit_value_missing"},
                )
            await self.finalize_execution_projection(
                flight,
                captured,
                target_transcript_message_count=result.value.transcript_message_count,
                request_projection=next((value.request_context for value in reversed(interactions)
                                         if value.request_context is not None), None),
                confirmed_interactions=(tuple(interactions) or confirmed_interactions)
                    if result.error is None else (),
                confirmed_interaction_producer=(execution_id, captured.producer_generation)
                    if execution_id is not None and captured.producer_generation is not None else None,
            )
            if interactions or result.error is not None:
                self._report_model_progress(
                    captured.run.agent_run_id, (execution_id, captured.producer_generation),
                    tuple(interactions) if result.error is None else None,
                )
            if (result.error is None and projection_receipt is not None and confirmation is not None
                    and self._projection_confirmations.get(captured.run.agent_run_id) is confirmation):
                try:
                    confirmation(*projection_receipt)
                except Exception:
                    _logger.warning("projection receipt consumer failed", exc_info=True)
            if result.cancelled:
                raise asyncio.CancelledError
        elif result.state is DurableCommitState.NOT_COMMITTED:
            await self.abandon_execution_projection(flight)
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        elif result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            self._report_model_progress(
                captured.run.agent_run_id, (execution_id, captured.producer_generation), None,
            )
            integrity = AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "projection commit left partial durable state",
            )
            await self._fence_durability_flight(flight, integrity)
            raise integrity from result.error
        else:
            self._report_model_progress(
                captured.run.agent_run_id, (execution_id, captured.producer_generation), None,
            )
            _logger.error(
                "projection commit unresolved; flight retained: agent_run=%s token=%s",
                flight.agent_run_id,
                flight.token,
            )
            unknown = AIError(
                ErrorCode.STORAGE_COMMIT_UNKNOWN,
                "projection commit outcome is unresolved",
            )
            await self._fence_durability_flight(flight, unknown)
            raise unknown from result.error
        _logger.debug(
            "step projection flushed: domain=%s backend=%s agent_run=%s "
            "events=%s checkpoints=%s duration_ms=%.3f",
            PersistenceDomain.TRACE.value,
            type(archive).__name__,
            flight.agent_run_id,
            len(captured.events),
            len(captured.checkpoints),
            (monotonic() - started) * 1000,
        )

    async def flush_execution_projection(
        self, agent_run_id: str, *, execution_id: str,
        producer_generation: int | None = None, deferred: bool = False,
        require_durable: bool = False,
    ) -> None:
        if require_durable and self._archive_for_run(PersistenceDomain.TRACE, agent_run_id) is None:
            raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
        operation = self._flush_execution_projection(
            agent_run_id, execution_id=execution_id,
            producer_generation=producer_generation, deferred=deferred,
        )
        if deferred:
            await operation
        else:
            await self._settle_observation_boundary(operation)

    async def _flush_execution_projection(
        self,
        agent_run_id: str,
        *,
        execution_id: str,
        producer_generation: int | None = None,
        deferred: bool = False,
    ) -> None:
        if self._archive_for_run(PersistenceDomain.TRACE, agent_run_id) is None:
            await self._ensure_business()
            # A transient route is observable only through its local staging
            # owner; there is no archive projection to commit or acknowledge.
            self.trace_persistence.dirty.discard(agent_run_id)
            return
        offset = self.trace_persistence.offsets.get(agent_run_id)
        if (agent_run_id in self.trace_persistence.dirty and offset is not None
                and offset.observation_execution_id is not None):
            if (execution_id != offset.observation_execution_id
                    or producer_generation is not None
                    and producer_generation != offset.observation_producer_generation):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            producer_generation = offset.observation_producer_generation
        elif producer_generation is None:
            producer_generation = self._execution_producers.get(agent_run_id, (None, None))[1]
        if deferred:
            await self.trace_persistence.defer(
                agent_run_id, execution_id=execution_id,
                producer_generation=producer_generation,
            )
            return
        await self.trace_persistence.stop(
            agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
        )
        if not self.trace_persistence.buffered(agent_run_id):
            await self._commit_execution_projection(
                agent_run_id, execution_id=execution_id,
                producer_generation=producer_generation,
            )

    async def _commit_execution_projection(
        self, agent_run_id: str, *, execution_id: str,
        producer_generation: int | None = None,
    ) -> None:
        """Publish a captured projection after scheduling ownership is settled."""
        captured = await self.capture_execution_projection(
            agent_run_id,
        )
        if captured is None:
            return
        projection, flight = captured
        if producer_generation is not None:
            projection = replace(projection, producer_generation=producer_generation)
        await self.commit_captured_execution_projection(
            projection,
            flight,
            execution_id=execution_id,
        )







    async def _settle_observation_boundary(
        self, operation: Awaitable[_BoundaryResult], *,
        cancellation_cleanup: Callable[[_BoundaryResult], Awaitable[None]] | None = None,
    ) -> _BoundaryResult:
        """Keep cancellation outside the whole checkpoint, drain, or release."""
        async def run() -> _BoundaryResult:
            return await operation

        value, error, cancelled = await await_owned_task(
            asyncio.create_task(run()), self._background_tasks,
        )
        if error is not None:
            raise error
        result = cast(_BoundaryResult, value)
        if cancelled:
            if cancellation_cleanup is not None:
                await self._settle_observation_boundary(cancellation_cleanup(result))
            raise asyncio.CancelledError
        return result

    async def flush_dirty_execution_projections(self, *, execution_id: str) -> None:
        for agent_run_id in tuple(self.trace_persistence.dirty):
            await self.flush_execution_projection(agent_run_id, execution_id=execution_id)


    async def verify_terminal_attempts(
        self, *, candidate_agent_run_ids: tuple[str, ...], required_agent_run_id: str | None
    ) -> None:
        for agent_run_id in dict.fromkeys(candidate_agent_run_ids):
            if required_agent_run_id != agent_run_id:
                continue
            checkpoint = (await self.checkpoint_persistence.reader.latest_snapshot(run_id=agent_run_id, include_interrupted=True)
                          if self.execution_persistence(agent_run_id)[1]
                          else await self.latest_checkpoint(agent_run_id=agent_run_id, include_interrupted=True))
            if checkpoint is None and not self.execution_persistence(agent_run_id)[1]:
                archive = self._archive_for_run(PersistenceDomain.CONVERSATION, agent_run_id)
                if archive is not None:
                    # A prepared handoff may outlive this Runtime's staging.
                    checkpoint = await archive.latest_checkpoint(
                        agent_run_id=agent_run_id, include_interrupted=True,
                    )
                    if checkpoint is not None and checkpoint.agent_run_id != agent_run_id:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "run_persistence", "reason": "terminal_attempt_checkpoint_run_mismatch"},
                        )
            if checkpoint is None or checkpoint.state != "complete":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "run_persistence", "reason": "terminal_attempt_completed_checkpoint_missing"},
                )

    async def release_execution_staging(self, execution_id: str) -> None:
        """Release only this producer's captured runs after durable handoff."""
        await self.release_staging_many(
            candidate_agent_run_ids=tuple(
                run_id for run_id, producer in self._execution_producers.items()
                if producer[0] == execution_id
            ),
            execution_id=execution_id,
        )

    async def release_staging_many(
        self, *, candidate_agent_run_ids: tuple[str, ...], execution_id: str | None = None,
    ) -> None:
        await self._settle_observation_boundary(self._release_staging_many(
            candidate_agent_run_ids=candidate_agent_run_ids, execution_id=execution_id,
        ))

    async def discard_unsubmitted_execution_staging(self, execution_id: str) -> None:
        """Release a stopped pending turn with no submitted source operation.

        The Runtime holds its pending boundary, has joined its worker/renewal and
        source tasks, and has released its ephemeral claim. Source absence alone
        cannot establish these preconditions or resolve an unknown submission.
        """
        await self._settle_observation_boundary(self._discard_unsubmitted_execution_staging(execution_id))

    async def _discard_unsubmitted_execution_staging(self, execution_id: str) -> None:
        await self._ensure_business()
        repository = self._execution_repository
        if repository is None or self._tenant_id is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "execution_repository_or_tenant_missing"},
            )
        producers = tuple((run_id, producer) for run_id, producer in self._execution_producers.items()
                          if producer[0] == execution_id)
        for agent_run_id, producer in producers:
            if producer[1] != 2 or agent_run_id in self._terminal_seals:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            await self.trace_persistence.stop(agent_run_id, publish=False)
            await self.wait_projection_flight(agent_run_id)

        async def require_absent(_transaction: StateTransaction) -> None:
            execution = await repository.get(execution_id, tenant_id=self._tenant_id)
            if execution is not None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)

        await repository.state_store.read(require_absent)
        for agent_run_id, producer in producers:
            async with self._history_lock.hold(agent_run_id):
                if (self._execution_producers.get(agent_run_id) != producer
                        or agent_run_id in self._durability_flights or agent_run_id in self._terminal_seals):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            await self.trace_persistence.discard(agent_run_id)
        await self.trace_persistence.settle_execution_cleanup(execution_id)
        for agent_run_id, producer in producers:
            async with self._history_lock.hold(agent_run_id):
                if (self._execution_producers.get(agent_run_id) != producer
                        or agent_run_id in self._durability_flights or agent_run_id in self._terminal_seals):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                self.trace_persistence.dirty.discard(agent_run_id)
        await self._release_staging_many(
            candidate_agent_run_ids=tuple(run_id for run_id, _producer in producers), execution_id=execution_id,
        )

    async def discard_revoked_producer_staging(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        terminal_execution: ExecutionRecord | None = None,
        terminal_publication: ExecutionTerminalPublication | None = None,
        settle_cleanup: bool = False,
    ) -> None:
        """Release a quiescent producer's uncommitted tail after revocation proof."""
        await self._settle_observation_boundary(self._discard_revoked_producer_staging(
            agent_run_id, execution_id=execution_id, producer_generation=producer_generation,
            terminal_execution=terminal_execution,
            terminal_publication=terminal_publication,
            settle_cleanup=settle_cleanup,
        ))

    async def _discard_revoked_producer_staging(
        self, agent_run_id: str, *, execution_id: str, producer_generation: int,
        terminal_execution: ExecutionRecord | None = None,
        terminal_publication: ExecutionTerminalPublication | None = None,
        settle_cleanup: bool = False,
    ) -> None:
        await self._ensure_business()
        async with self._history_lock.hold(agent_run_id):
            if (agent_run_id not in self.trace_persistence.dirty
                    and agent_run_id not in self._execution_producers):
                return
            if self._execution_producers.get(agent_run_id) != (execution_id, producer_generation):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        await self.trace_persistence.stop(agent_run_id, publish=False)
        await self.wait_projection_flight(agent_run_id)
        archive = self._archives.get(PersistenceDomain.TRACE)
        if not isinstance(archive, StateStepArchive):
            if archive is None and agent_run_id not in self.trace_persistence.dirty:
                return
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "run_persistence", "reason": "pending_trace_archive_missing"},
            )
        await archive.require_revoked_execution_producer(
            execution_id=execution_id, producer_generation=producer_generation,
            terminal_execution=terminal_execution,
            terminal_publication=terminal_publication,
        )
        await self.trace_persistence.discard(agent_run_id)
        if settle_cleanup:
            await self.trace_persistence.settle_execution_cleanup(execution_id)
        async with self._history_lock.hold(agent_run_id):
            if (self._execution_producers.get(agent_run_id) != (execution_id, producer_generation)
                    or agent_run_id in self._durability_flights):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            self.trace_persistence.dirty.discard(agent_run_id)
        await self._release_staging_many(
            candidate_agent_run_ids=(agent_run_id,), execution_id=execution_id,
        )
        _logger.info("revoked producer staging released: agent_run=%s execution=%s generation=%s",
                     agent_run_id, execution_id, producer_generation)

    async def _release_staging_many(
        self,
        *,
        candidate_agent_run_ids: tuple[str, ...],
        execution_id: "str | None" = None,
    ) -> None:
        for agent_run_id in dict.fromkeys(candidate_agent_run_ids):
            await self.trace_persistence.stop(agent_run_id)
            while True:
                completion: asyncio.Future[None] | None = None
                seal_owner: str | None = None
                seal_token: str | None = None
                async with self._history_lock.hold(agent_run_id):
                    existing = self._durability_flights.get(agent_run_id)
                    if existing is not None:
                        completion = existing.completion
                    else:
                        if agent_run_id in self.trace_persistence.dirty:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "run_persistence", "reason": "released_trace_projection_still_dirty"},
                            )
                        self._publish_model_interaction_change(agent_run_id)
                        self._staging.release_agent_run_local(agent_run_id)
                        self._run_sources.pop(agent_run_id, None)
                        producer = self._execution_producers.pop(agent_run_id, None)
                        self._step_boundaries.pop(agent_run_id, None)
                        self._step_boundary_guards.pop(agent_run_id, None)
                        self._projection_confirmations.pop(agent_run_id, None)
                        self._model_progress.pop(agent_run_id, None)
                        self._atomic_step_runs.discard(agent_run_id)
                        self.invalidate_step_run(agent_run_id)
                        if producer is not None and self.capability_writes is not None:
                            self.capability_writes.release_run(agent_run_id, producer[0])
                        self._execution_persistence.pop(agent_run_id, None)
                        self._checkpoint_transcript_starts.pop(agent_run_id, None)
                        self._checkpoint_transcript_runs.pop(agent_run_id, None)
                        self.trace_persistence.offsets.pop(agent_run_id, None)
                        self.trace_persistence.release(agent_run_id)
                        self.trace_persistence.dirty.discard(agent_run_id)
                        for archive in self._archives.values():
                            if isinstance(archive, StateStepArchive):
                                archive.release_runtime_cache(agent_run_id)
                        seal = self._terminal_seals.get(agent_run_id)
                        if seal is not None and seal.execution_id == execution_id:
                            seal_owner = seal.execution_id
                            seal_token = seal.token
                if completion is None:
                    break
                await asyncio.shield(completion)
            if seal_owner is not None and seal_token is not None:
                await self._release_terminal_seal_if_owned(
                    agent_run_id,
                    execution_id=seal_owner,
                    token=seal_token,
                )
                _logger.warning(
                    "terminal seal discarded on staging release: agent_run=%s "
                    "execution=%s",
                    agent_run_id,
                    seal_owner,
                )

    async def release_archive(
        self, runtime_domain: PersistenceDomain, agent_run_id: str, *,
        execution_id: str | None = None,
    ) -> None:
        await self._settle_observation_boundary(self._release_archive(
            runtime_domain, agent_run_id, execution_id=execution_id,
        ))

    async def _release_archive(
        self,
        runtime_domain: PersistenceDomain,
        agent_run_id: str,
        *,
        execution_id: str | None = None,
    ) -> None:
        archive = self._archives.get(runtime_domain)
        if archive is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        await self.trace_persistence.stop(agent_run_id, publish=False)
        while True:
            completion: asyncio.Future[None] | None = None
            flight: _AgentRunDurabilityFlight | None = None
            async with self._history_lock.hold(agent_run_id):
                existing = self._durability_flights.get(agent_run_id)
                if existing is not None:
                    completion = existing.completion
                else:
                    if runtime_domain is PersistenceDomain.TRACE:
                        self._ensure_run_mutable(agent_run_id)
                    flight = self._install_durability_flight_locked(
                        agent_run_id,
                        _AgentRunDurabilityKind.RELEASE,
                    )
            if completion is not None:
                await asyncio.shield(completion)
                continue
            if flight is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)

            async def operation() -> None:
                await archive.release_agent_run(
                    agent_run_id,
                    execution_id=execution_id,
                )

            async def readback() -> CommitObservation[None]:
                try:
                    observed = await archive.get_agent_run(agent_run_id=agent_run_id)
                except AIError as error:
                    return CommitObservation(DurableCommitState.UNRESOLVED, error=error)
                return (
                    CommitObservation(DurableCommitState.COMMITTED)
                    if observed is None
                    else CommitObservation(DurableCommitState.NOT_COMMITTED)
                )

            await self._settle_durability_flight(flight, operation, readback)
            await self.trace_persistence.discard(agent_run_id)
            self.trace_persistence.offsets.pop(agent_run_id, None)
            self.trace_persistence.release(agent_run_id)
            self.trace_persistence.dirty.discard(agent_run_id)
            return

    def _install_durability_flight_locked(
        self,
        agent_run_id: str,
        kind: _AgentRunDurabilityKind,
        *,
        token: str | None = None,
    ) -> _AgentRunDurabilityFlight:
        existing = self._durability_flights.get(agent_run_id)
        if existing is not None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        flight = _AgentRunDurabilityFlight(
            agent_run_id,
            token or uuid4().hex,
            kind,
            asyncio.get_running_loop().create_future(),
        )
        self._durability_flights[agent_run_id] = flight
        _logger.debug(
            "durability flight captured: agent_run=%s token=%s kind=%s",
            agent_run_id,
            flight.token,
            kind.value,
        )
        return flight

    async def _finalize_durability_flight(
        self,
        flight: _AgentRunDurabilityFlight,
    ) -> None:
        async with self._history_lock.hold(flight.agent_run_id):
            if self._durability_flights.get(flight.agent_run_id) is not flight:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            del self._durability_flights[flight.agent_run_id]
        if not flight.completion.done():
            flight.completion.set_result(None)
        _logger.debug(
            "durability flight finalized: agent_run=%s token=%s kind=%s",
            flight.agent_run_id,
            flight.token,
            flight.kind.value,
        )

    async def _abandon_durability_flight(
        self,
        flight: _AgentRunDurabilityFlight,
    ) -> None:
        async with self._history_lock.hold(flight.agent_run_id):
            if self._durability_flights.get(flight.agent_run_id) is not flight:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            del self._durability_flights[flight.agent_run_id]
        if not flight.completion.done():
            flight.completion.set_result(None)
        _logger.info(
            "durability flight abandoned: agent_run=%s token=%s kind=%s",
            flight.agent_run_id,
            flight.token,
            flight.kind.value,
        )

    async def _fence_durability_flight(
        self,
        flight: _AgentRunDurabilityFlight,
        error: AIError,
    ) -> None:
        async with self._history_lock.hold(flight.agent_run_id):
            current = self._durability_flights.get(flight.agent_run_id)
            if current is not flight or current.token != flight.token:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            completion = flight.completion
        if not completion.done():
            completion.set_exception(error)

            def consume(future: asyncio.Future[None]) -> None:
                future.exception()

            completion.add_done_callback(consume)
        _logger.error(
            "durability flight fenced: agent_run=%s token=%s kind=%s code=%s",
            flight.agent_run_id,
            flight.token,
            flight.kind.value,
            error.code.value,
        )

    async def _settle_durability_flight(
        self,
        flight: _AgentRunDurabilityFlight,
        operation: Callable[[], Awaitable[None]],
        readback: Callable[[], Awaitable[CommitObservation[None]]],
    ) -> None:
        result = await run_durable_commit(
            operation,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            await self._finalize_durability_flight(flight)
            if result.cancelled:
                raise asyncio.CancelledError
            return
        if result.state is DurableCommitState.NOT_COMMITTED:
            await self._abandon_durability_flight(flight)
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            integrity = AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "durability flight left partial durable state",
            )
            await self._fence_durability_flight(flight, integrity)
            raise integrity from result.error
        _logger.error(
            "durability flight unresolved: agent_run=%s token=%s kind=%s",
            flight.agent_run_id,
            flight.token,
            flight.kind.value,
        )
        unknown = AIError(
            ErrorCode.STORAGE_COMMIT_UNKNOWN,
            "durability flight commit outcome is unresolved",
        )
        await self._fence_durability_flight(flight, unknown)
        raise unknown from result.error

    async def preflight_close(self) -> None:
        await self._settle_observation_boundary(self._preflight_close())

    async def _preflight_close(self) -> None:
        if self.capability_writes is not None:
            await self.capability_writes.close()
        for agent_run_id in tuple(self.trace_persistence.offsets):
            await self.trace_persistence.stop(agent_run_id)
        await self.trace_persistence.settle_buffers()
        for agent_run_id in tuple(self.trace_persistence.dirty):
            offset = self.trace_persistence.offsets.get(agent_run_id)
            if offset is not None and offset.observation_execution_id is not None:
                await self.flush_execution_projection(
                    agent_run_id, execution_id=offset.observation_execution_id,
                    producer_generation=offset.observation_producer_generation,
                )
        pending_tasks = tuple(
            task for task in self._background_tasks
            if not task.done() and task is not asyncio.current_task()
        )
        if self._durability_flights or pending_tasks or self._terminal_seals:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={
                    "phase": "step_preflight_close",
                    "pending_flights": len(self._durability_flights),
                    "pending_tasks": len(pending_tasks),
                    "pending_terminal_seals": len(self._terminal_seals),
                },
            )
        self._preflight = True

    async def close(self) -> None:
        if not self._preflight:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        for subscriptions in tuple(self._model_interaction_subscriptions.values()):
            for subscription in tuple(subscriptions):
                await subscription.close()
        self.checkpoint_persistence.reader.clear_confirmed_runs()
        self._step_boundaries.clear()
        self._step_boundary_guards.clear()
        self._projection_confirmations.clear()
        self._model_progress.clear()
        self._atomic_step_runs.clear()
        self._checkpoint_transcript_starts.clear()
        self._checkpoint_transcript_runs.clear()
        await self._staging.close()
        for archive in self._archives.values():
            await archive.close()
        self._initialized = False

    async def _ensure_business(self) -> None:
        if not self._initialized:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)


def _agent_run_identity(run: AgentRunRecord) -> tuple[object, ...]:
    return (
        run.agent_run_id,
        run.agent_conversation_id,
        run.parent_agent_run_id,
        run.agent_id,
        tuple(sorted(run.metadata.items())),
    )


from ._archive import ArchiveRoot, ContentArchive
from ._archive_read import ArchiveFrontierReader, ArchiveNodeRead, ArchiveNodeSlot
from ._model_interaction import (
    StagedContextProjection,
    StagedStreamAttemptRecord,
    build_context_projection,
    build_inline_context_projection,
    model_identity,
    project_public_messages,
    request_envelope,
)
from ._model_interaction_store import ModelInteractionStateStepArchive
from ._step_contracts import AgentRunHistoryCapture, CheckpointState, StepEventType, TOOL_ERROR_CODE_METADATA_KEY
from ._views import SESSION_HISTORY_VIEW_V1, project_execution_transcript_message, project_session_history_message

__all__ = ['NativeCheckpoint', 'AgentRunCheckpoint', 'AgentRunHistoryCapture', 'AgentRunRecord', 'AgentRunStore', 'ArchiveFrontierReader', 'ArchiveNodeRead', 'ArchiveNodeSlot', 'ArchiveRoot', 'CheckpointPersistence', 'CheckpointState', 'ContentArchive', 'ConversationPersistence', 'ExecutionProjectionBatch', 'ExecutionTerminalSealPlan', 'InMemoryStepArchive', 'LockOrderError', 'ModelInteractionStateStepArchive', 'OfficialStepReader', 'PreparedAgentRunCheckpoint', 'PreparedAgentRunCheckpointBatch', 'PreparedArchive', 'PreparedExecutionProjection', 'RuntimeAgentRunStore', 'SESSION_HISTORY_VIEW_V1', 'StagedContextProjection', 'StagedContextSpan', 'StagedModelInteraction', 'StagedStreamAttemptRecord', 'StagedTranscript', 'StagingAgentRunStore', 'StateStepArchive', 'StepEvent', 'StepEventType', 'StepRunAlreadyRegistered', 'TOOL_ERROR_CODE_METADATA_KEY', 'TracePersistence', 'build_context_projection', 'build_inline_context_projection', 'model_identity', 'project_execution_transcript_message', 'project_public_messages', 'project_session_history_message', 'request_envelope']
