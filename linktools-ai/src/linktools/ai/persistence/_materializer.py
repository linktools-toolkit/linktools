#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize Runtime repositories and their owned StateStore resources."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from linktools.core import environ

from ..core import validate_capability_id
from ..errors import AIError, ErrorCode
from ..storage import (
    CacheBackend,
    StorageRoute,
    StorageRetentionMode,
    ObjectStore,
    SqlStorageContext,
    build_object_sql_metadata,
)
from .contracts import (
    ArtifactRepositories,
    ConversationRepositories,
    EvaluationRepositories,
    ExecutionRepositories,
    MemoryRepositories,
    CheckpointRepositories,
    TaskRepositories,
)
from ._memory import InMemoryStateStore
from ._object_router import _RuntimeObjectRouter, build_runtime_object_router
from ._plan import PersistenceDomain, PersistencePlan
from .repositories import (
    ExecutionRepositoryImpl,
    OperationLedgerRepositoryImpl,
    SessionRepositoryImpl,
    ToolRepositoryImpl,
    RepositoryBase,
    build_repository_bundle,
)
from ._resource_scope import (
    MemoryResource, SqlResource, StorageResourceRequest, StorageResourceScope,
)
from ._retention import RuntimeRetentionController
from ._sql import SqlStateStore
from ._session_turn_sql import SqlSessionTurnReader, SqlSessionTurns
from ._step_materializer import build_runtime_agent_run_store
from .runs import RuntimeAgentRunStore
from .state import StateStore, state_store_key
from ._task_admission_repository import TaskAdmissionRepositoryImpl
from ._task_repository import TaskRepositoryImpl

if TYPE_CHECKING:
    from sqlalchemy import MetaData

    from .contracts import ToolStateRepository
    from .contracts import (
        ApprovalRepository,
        ArtifactRepository,
        BudgetRepository,
        ConversationHistoryRepository,
        EvaluationRepository,
        EventRepository,
        ExecutionRepository,
        ExternalCallRepository,
        IdempotencyRepository,
        MemoryRepository,
        OperationLedgerRepository,
        SessionRepository,
        TaskAdmissionRepository,
        TaskRepository,
    )

_logger = environ.get_logger("ai.runtime.state.materializer")


@dataclass(frozen=True, slots=True)
class _MaterializedRuntimeStorage:
    conversation: ConversationRepositories
    session_turn_reader: SqlSessionTurnReader | None
    execution: ExecutionRepositories
    memory: MemoryRepositories
    artifact: ArtifactRepositories
    task: TaskRepositories
    evaluation: EvaluationRepositories
    checkpoint: CheckpointRepositories
    objects: _RuntimeObjectRouter
    run_store: RuntimeAgentRunStore
    retention: RuntimeRetentionController
    stores: Mapping[PersistenceDomain, StateStore]
    capability_stores: Mapping[str, StateStore]
    durable_capability_ids: frozenset[str]
    close_actions: tuple[Callable[[], Awaitable[None]], ...]


@dataclass(frozen=True, slots=True)
class _RuntimeRepositories:
    conversation: ConversationRepositories
    execution: ExecutionRepositories
    memory: MemoryRepositories
    artifact: ArtifactRepositories
    task: TaskRepositories
    evaluation: EvaluationRepositories
    checkpoint: CheckpointRepositories


async def materialize_runtime_storage(
    plan: PersistencePlan,
    *,
    namespace: str,
    tenant_id: str,
    object_store: ObjectStore | None,
    read_only: bool = False,
    capability_routes: Mapping[str, StorageRoute] | None = None,
    register_cleanup: Callable[[tuple[Callable[[], Awaitable[None]], ...]], None],
) -> _MaterializedRuntimeStorage:
    from ._schema import build_runtime_sql_metadata
    from ._step_schema import build_step_domain_sql_metadata

    def configure_schema(domain: PersistenceDomain, metadata: "MetaData") -> None:
        build_runtime_sql_metadata(frozenset({domain}), metadata=metadata)
        if plan.route(domain).kind == "sqlite":
            build_step_domain_sql_metadata((domain,), metadata=metadata)
        if object_store is None:
            build_object_sql_metadata(metadata=metadata)

    requests = tuple(
        StorageResourceRequest(
            name=domain.value,
            route=plan.route(domain),
            configure_schema=partial(configure_schema, domain),
            defer_write_access_probe=(
                not read_only and domain is PersistenceDomain.TRACE
                and plan.route(PersistenceDomain.CONVERSATION).kind in {"sqlite", "sql"}
            ),
            native_content_index=domain in {
                PersistenceDomain.CONVERSATION, PersistenceDomain.EXECUTION,
                PersistenceDomain.TRACE, PersistenceDomain.CHECKPOINT,
            },
            uses_archive=domain in {
                PersistenceDomain.CONVERSATION, PersistenceDomain.EXECUTION,
                PersistenceDomain.TRACE, PersistenceDomain.CHECKPOINT,
            },
        )
        for domain in PersistenceDomain
    )
    participant_routes = dict(capability_routes or {})
    for identity in participant_routes:
        validate_capability_id(identity)
    requests += tuple(
        StorageResourceRequest(
            name=f"capability:{identity}", route=route,
            configure_schema=lambda metadata: build_runtime_sql_metadata(frozenset({PersistenceDomain.EXECUTION}), metadata=metadata),
        )
        for identity, route in participant_routes.items()
    )
    capability_stores: dict[str, StateStore] = {}
    stores: dict[PersistenceDomain, StateStore] = {}
    sql_contexts: dict[PersistenceDomain, SqlStorageContext] = {}
    cleanups: list[Callable[[], Awaitable[None]]] = []
    resources = StorageResourceScope()
    register_cleanup((resources.close,))
    await resources.initialize(
        requests, namespace=namespace, tenant_id=tenant_id, read_only=read_only,
    )
    cleanups.append(resources.close)
    session_turn_reader = None
    for domain, resource in zip(PersistenceDomain, resources.resources):
        selected = plan.route(domain).cache
        cache = selected if isinstance(selected, CacheBackend) else None
        store: StateStore
        if isinstance(resource, MemoryResource):
            store = InMemoryStateStore(resource.group, cache=cache,
                                       store_key=state_store_key(namespace, tenant_id, domain.value))
        else:
            store = SqlStateStore(
                resource.context.engine,
                metadata=resource.metadata,
                context=resource.context,
                runtime_domain=domain,
                group=resource.group,
                cache=cache,
                store_key=state_store_key(namespace, tenant_id, domain.value),
            )
            sql_contexts[domain] = resource.context
        if domain is PersistenceDomain.CONVERSATION and isinstance(resource, SqlResource):
            turn_store = SqlSessionTurnReader if read_only else SqlSessionTurns
            session_turn_reader = turn_store(resource.context, resource.metadata, namespace=namespace, tenant_id=tenant_id)
        stores[domain] = store
        cleanups.append(store.close)
        register_cleanup((store.close,))

    for (identity, route), resource in zip(participant_routes.items(), resources.resources[len(PersistenceDomain):]):
        partition = f"capability:{identity}"
        if isinstance(resource, MemoryResource):
            store = InMemoryStateStore(resource.group, cache=route.cache)
        else:
            store = SqlStateStore(
                resource.context.engine, metadata=resource.metadata, context=resource.context,
                runtime_domain=partition, group=resource.group, cache=route.cache,
                store_key=state_store_key(namespace, tenant_id, partition),
            )
        capability_stores[identity] = store
        cleanups.append(store.close)
        register_cleanup((store.close,))

    for store in (*stores.values(), *capability_stores.values()):
        await store.initialize()

    execution_store = stores[PersistenceDomain.EXECUTION]
    execution_group = execution_store.storage_group
    if stores[PersistenceDomain.CHECKPOINT].storage_group is not execution_group:
        raise AIError(
            ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
            "checkpoint and execution must share a StateStorageGroup",
        )
    trace_store = stores[PersistenceDomain.TRACE]
    if (trace_store.storage_group is not execution_group
            and (session_turn_reader is None or not isinstance(trace_store, SqlStateStore))):
        raise AIError(
            ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
            "A separate Trace route requires SQL Conversation and Trace storage",
        )

    bundles: dict[PersistenceDomain, dict[str, RepositoryBase]] = {
        domain: build_repository_bundle(
            stores[domain], namespace=namespace, tenant_id=tenant_id, domain=domain
        )
        for domain in PersistenceDomain
        if domain not in {PersistenceDomain.TASK, PersistenceDomain.TRACE}
    }
    if session_turn_reader is None:
        bundles[PersistenceDomain.CONVERSATION]["sessions"] = SessionRepositoryImpl(
            stores[PersistenceDomain.CONVERSATION], namespace=namespace, tenant_id=tenant_id,
        )
    task_store = stores[PersistenceDomain.TASK]
    bundles[PersistenceDomain.TASK] = {
        "operations": OperationLedgerRepositoryImpl(
            task_store,
            namespace=namespace,
            tenant_id=tenant_id,
            domain=PersistenceDomain.TASK,
        ),
        "tasks": TaskRepositoryImpl(
            task_store,
            namespace=namespace,
            tenant_id=tenant_id,
        ),
        "admissions": TaskAdmissionRepositoryImpl(
            task_store,
            namespace=namespace,
            tenant_id=tenant_id,
        ),
    }
    components = tuple(
        value
        for bundle in bundles.values()
        for value in bundle.values()
    )
    from .state import StateContentDependencies
    checkpoint_store = stores[PersistenceDomain.CHECKPOINT]
    if checkpoint_store is not execution_store:
        if isinstance(execution_store, StateContentDependencies):
            execution_store.bind_content_dependency(checkpoint_store)
    if checkpoint_store is execution_store or isinstance(execution_store, StateContentDependencies):
        for component in bundles[PersistenceDomain.EXECUTION].values():
            component.bind_pending_operation_source(checkpoint_store)
    for component in _unique(components):
        register_cleanup((component.close,))
    for component in _unique(components):
        await component.initialize_content(create=not read_only, deferred=True)
        await component.initialize()

    repositories = _repositories(bundles)
    objects = build_runtime_object_router(
        plan, object_store, stores, sql_contexts,
        namespace=namespace, tenant_id=tenant_id,
    )
    register_cleanup((objects.drain_reads, objects.preflight_close))
    executions = repositories.execution.executions
    if type(executions) is ExecutionRepositoryImpl:
        executions.bind_archive_object_reader(partial(objects.read_archive_object, PersistenceDomain.EXECUTION))
    tools = repositories.checkpoint.tools
    if type(tools) is ToolRepositoryImpl:
        tools.bind_archive_object_reader(partial(objects.read_archive_object, PersistenceDomain.CHECKPOINT))
    run_store = build_runtime_agent_run_store(
        plan,
        stores,
        objects,
        history_repository=repositories.conversation.histories,
        execution_repository=repositories.execution.executions,
        tool_repository=repositories.checkpoint.tools,
        namespace=namespace,
        tenant_id=tenant_id,
    )
    register_cleanup((run_store.preflight_close, run_store.close))
    await run_store.initialize()
    if session_turn_reader is not None:
        transcript = run_store.conversation_persistence.archive.transcript_repository
        native = transcript._native_messages
        if native is None:
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, "SQL session turns require native message storage")
        conversation_store = stores[PersistenceDomain.CONVERSATION]
        session_turn_reader.bind_transcript_reader(conversation_store, transcript.content_archive, native.capture_message_roots)
        session_turn_reader.bind_input_reader(partial(objects.read_object, PersistenceDomain.EXECUTION))
        if isinstance(session_turn_reader, SqlSessionTurns):
            session_turn_reader.bind_transcript_writer(conversation_store, transcript.content_archive, native)
    retention = RuntimeRetentionController(
        conversation=repositories.conversation,
        execution=repositories.execution,
        objects=objects,
        plan=plan,
        namespace=namespace,
    )
    register_cleanup((retention.close,))
    actions: list[Callable[[], Awaitable[None]]] = [
        run_store.preflight_close,
        objects.drain_reads,
        objects.preflight_close,
        retention.close,
        run_store.close,
        repositories.execution.budgets.close,
    ]
    actions.extend(cleanups[1:])
    actions.append(resources.close)
    _logger.info(
        "runtime storage materialized: namespace=%s domains=%s",
        namespace,
        ",".join(domain.value for domain in PersistenceDomain),
    )
    return _MaterializedRuntimeStorage(
        conversation=repositories.conversation,
        session_turn_reader=session_turn_reader,
        execution=repositories.execution,
        memory=repositories.memory,
        artifact=repositories.artifact,
        task=repositories.task,
        evaluation=repositories.evaluation,
        checkpoint=repositories.checkpoint,
        objects=objects,
        run_store=run_store,
        retention=retention,
        stores=dict(stores),
        capability_stores=capability_stores,
        durable_capability_ids=frozenset(identity for identity, route in participant_routes.items() if route.retention is StorageRetentionMode.DURABLE),
        close_actions=tuple(actions),
    )


def _repositories(
    bundles: Mapping[PersistenceDomain, Mapping[str, RepositoryBase]],
) -> _RuntimeRepositories:
    try:
        return _RuntimeRepositories(
            conversation=ConversationRepositories(
                cast("SessionRepository | None", bundles[PersistenceDomain.CONVERSATION].get("sessions")),
                cast("ConversationHistoryRepository", bundles[PersistenceDomain.CONVERSATION]["histories"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.CONVERSATION]["operations"]),
            ),
            execution=ExecutionRepositories(
                cast("ExecutionRepository", bundles[PersistenceDomain.EXECUTION]["executions"]),
                cast("EventRepository", bundles[PersistenceDomain.EXECUTION]["events"]),
                cast("IdempotencyRepository", bundles[PersistenceDomain.EXECUTION]["idempotency"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.EXECUTION]["operations"]),
                cast("BudgetRepository", bundles[PersistenceDomain.EXECUTION]["budgets"]),
            ),
            memory=MemoryRepositories(
                cast("MemoryRepository", bundles[PersistenceDomain.MEMORY]["records"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.MEMORY]["operations"]),
            ),
            artifact=ArtifactRepositories(
                cast("ArtifactRepository", bundles[PersistenceDomain.ARTIFACT]["records"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.ARTIFACT]["operations"]),
            ),
            task=TaskRepositories(
                cast("TaskRepository", bundles[PersistenceDomain.TASK]["tasks"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.TASK]["operations"]),
                cast("TaskAdmissionRepository", bundles[PersistenceDomain.TASK]["admissions"]),
            ),
            evaluation=EvaluationRepositories(
                cast("EvaluationRepository", bundles[PersistenceDomain.EVALUATION]["records"]),
                cast("IdempotencyRepository", bundles[PersistenceDomain.EVALUATION]["idempotency"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.EVALUATION]["operations"]),
            ),
            checkpoint=CheckpointRepositories(
                cast("ApprovalRepository", bundles[PersistenceDomain.CHECKPOINT]["approvals"]),
                cast("ExternalCallRepository", bundles[PersistenceDomain.CHECKPOINT]["external_calls"]),
                cast("OperationLedgerRepository", bundles[PersistenceDomain.CHECKPOINT]["operations"]),
                cast("ToolStateRepository", bundles[PersistenceDomain.CHECKPOINT]["tools"]),
            ),
        )
    except KeyError as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "materializer", "reason": "domain_repository_missing"},
        ) from error


def _unique(values: tuple[RepositoryBase, ...]) -> tuple[RepositoryBase, ...]:
    result: list[RepositoryBase] = []
    seen: set[int] = set()
    for value in values:
        if id(value) not in seen:
            result.append(value)
            seen.add(id(value))
    return tuple(result)


__all__ = ["materialize_runtime_storage"]
