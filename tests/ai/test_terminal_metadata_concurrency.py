#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.persistence.commands import TerminalConversationWrite
"""Terminal ownership preserves concurrent dependency retention metadata."""
from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import model_features

from linktools.ai.persistence import Persistence
from linktools.ai.capability import TraceCapability
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import (
    ExecutionEventType,
    ExecutionStatus,
    PersistenceDomain,
    StopReason,
    UsageMetrics,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage, PersistencePlan
from linktools.ai.storage import StorageRoute
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.persistence.contracts import (
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    ResultRecord,
    ExecutionRecoveryDetail,
    RecoveryHandoffPhase,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
)
from linktools.ai.persistence._runtime_commands import StateCommands
from .test_history_projection_conformance import _record
from .test_session_admission import _session
from .test_evaluation_consumers import CONTEXT, PRINCIPAL, FixtureModels


def _storage(tmp_path: Path, backend: str, split_session: bool) -> PersistenceStorage:
    if split_session:
        # These cases exercise the Execution-owned retention ledger against a
        # separate conversation store. Native SQL turns own a different ledger.
        route = (
            StorageRoute.memory()
            if backend == "memory"
            else StorageRoute.sqlite(tmp_path / "execution" / "runtime.db", exclusive_writer=True)
            if backend == "local_sqlite"
            else StorageRoute.sqlite(tmp_path / "execution.db")
        )
        return PersistenceStorage(
            PersistencePlan(
                execution=route,
                conversation=StorageRoute.memory(),
            )
        )
    if backend == "memory":
        return PersistenceStorage.in_memory()
    if backend == "local_sqlite":
        return PersistenceStorage.from_root(tmp_path / "runtime", exclusive_writer=True)
    return PersistenceStorage.sqlite(tmp_path / "runtime.db")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "split_session"),
    (
        ("memory", False),
        ("local_sqlite", False),
        ("sqlite", False),
        ("local_sqlite", True),
        ("sqlite", True),
    ),
)
@pytest.mark.parametrize("hold_change", ("acquire", "release"))
async def test_terminal_preserves_concurrent_hold_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    split_session: bool,
    hold_change: str,
) -> None:
    original_success = _RuntimeTerminalOutcome.commit_success
    original_body = (
        _TerminalCheckpointPublisher.commit_locked
    )
    changed = []
    terminal_results = []

    async def prepare_hold(self, execution, binding, output, usage, agent_run_id, **kwargs):
        if hold_change == "release":
            await self._backend._execution.executions.acquire_dependency_hold(
                execution.execution_id,
                tenant_id=self._backend._tenant_id,
                hold_id="dependent",
            )
        return await original_success(
            self, execution, binding, output, usage, agent_run_id, **kwargs
        )

    async def interleave(self, current, commit, **kwargs):
        if commit.execution.status is ExecutionStatus.SUCCEEDED:
            operation = (
                self._backend._execution.executions.acquire_dependency_hold
                if hold_change == "acquire"
                else self._backend._execution.executions.release_dependency_hold
            )
            await operation(
                current.execution_id,
                tenant_id=self._backend._tenant_id,
                hold_id="dependent",
            )
            observed = await self._backend._execution.executions.get(
                current.execution_id,
                tenant_id=self._backend._tenant_id,
            )
            assert observed is not None
            assert observed.revision == current.revision + 1
            assert (
                replace(
                    observed,
                    revision=current.revision,
                    updated_at=current.updated_at,
                    dependency_hold_ids=current.dependency_hold_ids,
                )
                == current
            )
            changed.append(observed)
            terminal_results.append(commit.result)
        return await original_body(self, current, commit, **kwargs)

    monkeypatch.setattr(_RuntimeTerminalOutcome, "commit_success", prepare_hold)
    monkeypatch.setattr(
        _TerminalCheckpointPublisher,
        "commit_locked",
        interleave,
    )
    group = RuntimeFeatures("terminal-metadata")
    group.agent(
        "default", model="default", allow_tools=(), allow_skills=(), allow_subagents=()
    )
    state = _storage(tmp_path, backend, split_session)
    group.capability(TraceCapability(), scope="runtime")
    if split_session:
        configure_execution(group, retain_history=True)
    async with Persistence.open('terminal-metadata', storage=state, tenant_id='evaluation-consumers') as persistence_146, Runtime.open(persistence=persistence_146, context=CONTEXT, features=model_features(FixtureModels(), group)) as runtime:
        agent = runtime.agents.get()
        if split_session:
            assert persistence_146.conversation.sessions.state_store.storage_group is not (
                persistence_146.execution.executions.state_store.storage_group
            )
            await agent.create_session("session", principal=PRINCIPAL)
            handle = await agent.session("session").start("hello", principal=PRINCIPAL)
        else:
            handle = await agent.start("hello", principal=PRINCIPAL)
        result = (await handle.wait(timeout_seconds=20)).result
        assert changed, (result.error_diagnostics.traceback if result.error_diagnostics is not None else result)
        assert result.status is ExecutionStatus.SUCCEEDED
        observed = await runtime._state.execution.executions.get(
            handle.execution_id, tenant_id=runtime.tenant_id
        )
        assert observed is not None
        assert observed.dependency_hold_ids == changed[-1].dependency_hold_ids
        assert observed.updated_at >= changed[-1].updated_at
        assert observed.result == terminal_results[-1]
        assert observed.result.usage.model_requests == 1
        assert (
            await runtime._state.execution.executions.get_history_seal(
                handle.execution_id, tenant_id=runtime.tenant_id
            )
            is not None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "split_session"),
    (("memory", False), ("local_sqlite", False), ("sqlite", False), ("sqlite", True)),
)
@pytest.mark.parametrize(
    "post_commit_change",
    ("hold", "clock", "binding", "result", "event", "status", "seal", "recovery"),
)
async def test_unknown_terminal_commit_verifies_semantics_and_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    split_session: bool,
    post_commit_change: str,
) -> None:
    state = _storage(tmp_path, backend, split_session)
    state = Persistence(state)
    await state.initialize(namespace="terminal-readback", tenant_id="tenant")
    repository = state.execution.executions
    current = _record(ExecutionStatus.STARTED, 0)
    if split_session:
        assert state.conversation.sessions.state_store.storage_group is not repository.state_store.storage_group
        current = replace(current, session_id="session")
        await state.conversation.sessions.create(
            replace(_session(), active_execution_id="execution")
        )
    result = ResultRecord(None, StopReason.ERROR, UsageMetrics(), current.updated_at)
    terminal = replace(
        current,
        status=ExecutionStatus.FAILED,
        error_code=ErrorCode.EXECUTION_FAILED.value,
    )
    commit = ExecutionTerminalCommit(
        current.revision,
        current.event_seq,
        terminal,
        result,
        ExecutionEventType.EXECUTION_FAILED,
        {"error_code": ErrorCode.EXECUTION_FAILED.value, "safe_error_details": {}},
    )
    source_recovery = ExecutionRecoveryDetail(
        handoff_phase=RecoveryHandoffPhase.PREPARED,
        terminal_handoff=RecoveryTerminalHandoff(
            RecoveryTerminalOutcome(
                terminal.status,
                terminal.error_code,
                {},
                result.stop_reason,
                None,
                None,
                result.usage,
                commit.terminal_event_type,
                commit.terminal_event_payload,
                result.created_at,
            ),
            None,
            None,
        ),
    )
    target_recovery = replace(
        source_recovery,
        handoff_phase=RecoveryHandoffPhase.COMPLETED,
        terminal_handoff=None,
    )
    current = replace(current, recovery=source_recovery)
    commit = replace(commit, execution=replace(commit.execution, recovery=target_recovery))
    await repository.create_execution(current)
    commands = StateCommands(
        repository,
        namespace="terminal-readback",
        events=state.execution.events,
        conversation=state.conversation.sessions,
        conversation_run_store=state.run_store.read_store(PersistenceDomain.CONVERSATION),
        checkpoint=state.checkpoint,
        background_tasks=set(),
    )
    group = repository.state_store.storage_group
    original = group.mutate
    written = []

    async def lose_response(stores, callback):
        value = await original(stores, callback)
        if isinstance(value, ExecutionTerminalCommitResult):
            written.append(value)
            if post_commit_change == "hold":
                await repository.acquire_dependency_hold(
                    "execution", tenant_id="tenant", hold_id="after"
                )
                await repository.release_dependency_hold(
                    "execution", tenant_id="tenant", hold_id="after"
                )
            elif post_commit_change == "recovery":
                await repository.compare_and_swap(
                    "execution",
                    tenant_id="tenant",
                    expected_revision=value.execution.revision,
                    next_record=replace(value.execution, recovery=source_recovery, revision=value.execution.revision + 1),
                )
            elif post_commit_change == "seal":

                async def remove_seal(transaction):
                    key = repository._key("execution_history_seal", ("execution",))
                    stored = await transaction.get_record(key)
                    assert stored is not None
                    await transaction.delete_record(
                        key, expected_storage_revision=stored.storage_revision
                    )

                await repository.state_store.mutate(remove_seal)
            else:
                changed = (
                    replace(
                        value.execution,
                        updated_at=value.execution.updated_at - timedelta(seconds=1),
                    )
                    if post_commit_change == "clock"
                    else replace(
                        value.execution,
                        binding=replace(
                            value.execution.binding,
                            agent_spec=replace(value.execution.binding.agent_spec, model="other-route")
                        ),
                    )
                    if post_commit_change == "binding"
                    else replace(
                        value.execution,
                        result=replace(
                            result, created_at=result.created_at + timedelta(seconds=1)
                        ),
                    )
                    if post_commit_change == "result"
                    else replace(value.execution, status=ExecutionStatus.CANCELLED)
                    if post_commit_change == "status"
                    else replace(
                        value.execution,
                        event_seq=value.execution.event_seq + 1,
                    )
                )
                changed = replace(changed, revision=value.execution.revision + 1)
                if post_commit_change in {"result", "status"}:
                    with pytest.raises(AIError) as rejected:
                        await repository.compare_and_swap(
                            "execution", tenant_id="tenant",
                            expected_revision=value.execution.revision, next_record=changed,
                        )
                    assert rejected.value.code is ErrorCode.EXECUTION_RESULT_CONFLICT
                    assert await repository.get("execution", tenant_id="tenant") == value.execution

                    # Bypass the terminal owner only to simulate physical corruption.
                    # A regular CAS must never rewrite an established terminal fact.
                    from linktools.ai.persistence._repository_common import _RepositoryBase

                    async def corrupt(transaction):
                        stored = await transaction.get_record(repository._key("execution", ("execution",)))
                        assert stored is not None
                        replacement = await _RepositoryBase._projected_content(repository, stored, changed)
                        assert await transaction.replace_record(
                            replacement, expected_storage_revision=stored.storage_revision,
                        )

                    await repository.state_store.mutate(corrupt)
                else:
                    await repository.compare_and_swap(
                        "execution", tenant_id="tenant",
                        expected_revision=value.execution.revision, next_record=changed,
                    )
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
        return value

    await repository.acquire_dependency_hold(
        "execution", tenant_id="tenant", hold_id="before"
    )
    monkeypatch.setattr(group, "mutate", lose_response)
    try:
        if post_commit_change in {"hold", "clock"}:
            observed = await commands.commit_terminal_checkpoint(
                commit,
                expected_execution=current,
                conversation=TerminalConversationWrite(session_id=current.session_id),
            )
            assert observed.execution.status is ExecutionStatus.FAILED
            assert observed.result == result
            assert observed.execution.revision == written[0].execution.revision + (
                2 if post_commit_change == "hold" else 1
            )
            assert observed.execution.dependency_hold_ids == ("before",)
        else:
            with pytest.raises(AIError) as raised:
                await commands.commit_terminal_checkpoint(
                    commit,
                    expected_execution=current,
                    conversation=TerminalConversationWrite(session_id=current.session_id),
                )
            assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert len(written) == 1
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ("binding", "event", "status", "sealed", "recovery"))
async def test_terminal_rebase_rejects_semantic_changes_without_writes(
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="terminal-conflict", tenant_id="tenant")
    repository = state.execution.executions
    current = _record(ExecutionStatus.STARTED, 0)
    await repository.create_execution(current)
    result = ResultRecord(None, StopReason.ERROR, UsageMetrics(), current.updated_at)
    terminal = replace(
        current,
        status=ExecutionStatus.FAILED,
        error_code=ErrorCode.EXECUTION_FAILED.value,
    )
    commit = ExecutionTerminalCommit(
        current.revision,
        current.event_seq,
        terminal,
        result,
        ExecutionEventType.EXECUTION_FAILED,
        {"error_code": ErrorCode.EXECUTION_FAILED.value, "safe_error_details": {}},
    )
    commands = StateCommands(
        repository,
        namespace="terminal-conflict",
        events=state.execution.events,
        checkpoint=state.checkpoint,
        background_tasks=set(),
    )
    recovery = None
    if drift in {"sealed", "recovery"}:
        # A terminal seal without its terminal execution must never be treated as
        # a benign revision conflict, even when the execution is unchanged.
        if drift == "sealed":
            from linktools.ai.persistence._execution_commands import (
                _execution_history_seal,
            )

            seal = _execution_history_seal(
                commit,
                audit_events=(),
                projections=(),
                current_run=None,
                current_events=(),
                current_batch=None,
            )
            await repository.state_store.mutate(
                lambda tx: repository.put_history_seal_in_transaction(tx, seal)
            )
        else:
            from linktools.ai.persistence.contracts import (
                ExecutionRecoveryDetail,
                RecoveryHandoffPhase,
            )

            recovery = replace(current, revision=current.revision + 1,
                               recovery=ExecutionRecoveryDetail(handoff_phase=RecoveryHandoffPhase.COMPLETED))
            await repository.compare_and_swap("execution", tenant_id="tenant",
                                              expected_revision=current.revision, next_record=recovery)


        async def abort_mutation(stores, callback):
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

        monkeypatch.setattr(
            repository.state_store.storage_group, "mutate", abort_mutation
        )
    else:
        changed = (
            replace(
                current,
                binding=replace(
                    current.binding, agent_spec=replace(current.binding.agent_spec, model="other-route")
                ),
            )
            if drift == "binding"
            else replace(current, event_seq=current.event_seq + 1)
            if drift == "event"
            else replace(current, status=ExecutionStatus.RECOVERY_REQUIRED)
        )
        await repository.compare_and_swap(
            "execution",
            tenant_id="tenant",
            expected_revision=current.revision,
            next_record=replace(changed, revision=current.revision + 1),
        )
    before = await repository.get("execution", tenant_id="tenant")
    try:
        with pytest.raises(AIError) as raised:
            await commands.commit_terminal_checkpoint(
                commit, expected_execution=current
            )
        assert raised.value.code is (
            ErrorCode.STORAGE_INTEGRITY_ERROR
            if drift == "sealed"
            else ErrorCode.EXECUTION_RESULT_CONFLICT
        )
        assert await repository.get("execution", tenant_id="tenant") == before
        events = await state.execution.events.list(
            "execution", tenant_id="tenant", after_event_seq=0, limit=10
        )
        assert not events.items
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_stale_cancelled_worker_cannot_seal_resumed_attempt_before_run_registration() -> None:
    from .test_execution_recovery_commands import _commands
    from linktools.ai.persistence.codec import decode_domain, encode_domain

    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="unregistered-terminal-fence", tenant_id="tenant")
    try:
        repository = state.execution.executions
        original = replace(
            _record(ExecutionStatus.STARTED, 1), revision=1,
            producer_generation=1, producer_claim_id="original-producer",
        )
        original = replace(original, recovery=ExecutionRecoveryDetail(agent_run_id="run"))
        await repository.create_execution(original)
        resumed = await _commands(state).commit_resumed(original)
        commands = StateCommands(
            repository, namespace="unregistered-terminal-fence",
            events=state.execution.events, checkpoint=state.checkpoint,
            background_tasks=set(),
        )
        terminal = replace(
            resumed, status=ExecutionStatus.CANCELLED,
            error_code=ErrorCode.EXECUTION_CANCELLED.value,
        )
        commit = ExecutionTerminalCommit(
            resumed.revision, resumed.event_seq, terminal,
            ResultRecord(None, StopReason.CANCELLED, UsageMetrics(), resumed.updated_at),
            ExecutionEventType.EXECUTION_CANCELLED,
            {"error_code": ErrorCode.EXECUTION_CANCELLED.value, "safe_error_details": {}},
            producer_generation=original.revision,
        )
        assert decode_domain(encode_domain(commit), ExecutionTerminalCommit) == commit
        checkpoint = resumed
        handoff = replace(
            checkpoint, revision=checkpoint.revision + 1, recovery=replace(checkpoint.recovery,
            handoff_phase=RecoveryHandoffPhase.PREPARED,
            terminal_handoff=RecoveryTerminalHandoff(
                RecoveryTerminalOutcome(
                    terminal.status, terminal.error_code, {}, StopReason.CANCELLED,
                    None, None, UsageMetrics(), commit.terminal_event_type,
                    commit.terminal_event_payload, resumed.updated_at,
                ),
                "run", None,
            ),
        ))
        with pytest.raises(AIError) as stale_handoff:
            await commands.start_commands.commit_recovery_handoff(
                handoff, expected_revision=checkpoint.revision,
                producer_generation=original.revision,
            )
        assert stale_handoff.value.code is ErrorCode.STORAGE_CONFLICT
        assert await repository.get(original.execution_id, tenant_id="tenant") == checkpoint
        # Rereading the latest execution revision does not grant the old worker
        # authority over the replacement attempt, even before any run exists.
        with pytest.raises(AIError) as caught:
            await commands.commit_terminal_checkpoint(commit, expected_execution=resumed)
        assert caught.value.code is ErrorCode.STORAGE_CONFLICT
        assert await repository.get(original.execution_id, tenant_id="tenant") == resumed
        assert await repository.get_history_seal(original.execution_id, tenant_id="tenant") is None
        committed = await commands.commit_terminal_checkpoint(
            replace(commit, producer_generation=resumed.revision),
            expected_execution=resumed,
        )
        assert committed.execution.status is ExecutionStatus.CANCELLED
    finally:
        await state.close()
