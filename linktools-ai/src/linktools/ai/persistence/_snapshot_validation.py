#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate logical Runtime snapshot identities and cross-domain references."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from ..core import BudgetUsage, OperationLedgerInput
from ._archive import archive_content_scope
from ._budget_records import BudgetModelReservation, BudgetToolReservation
from ..errors import AIError, ErrorCode
from ..evaluation import EvidenceBundle, EvaluationReport, ComparisonReport
from ._evaluation_records import (
    EvaluationCaseRecord,
    EvaluationDatasetRecord,
    EvaluationTombstone,
    EvaluationContentTombstone,
    EvaluationCleanupRecord,
)
from ..task import (
    TaskGraphAdmission,
    TaskGraphSubmission,
    TaskSubmissionRef,
    TaskGraphView,
    TaskNode,
    TaskResultRef,
    TaskNodeView,
    TaskResultRecord,
)
from .codec import _decode_enveloped_domain, decode_envelope, decode_session_turn_commit, decode_execution_membership
from .contracts import (
    ApprovalRecord,
    ArtifactRecord,
    ContextProjection,
    ConversationHistoryIndexNodeRecord,
    ConversationHistoryRecord,
    EvaluationRecord,
    ExecutionHistorySealRecord,
    ExecutionRecord,
    ExternalCallRecord,
    IdempotencyRecord,
    MemoryRecord,
    ModelInteractionRecord,
    SessionRecord,
    SessionTurnCommit,
    StoredAgentRunCheckpoint,
    TaskPreparedInputRecord,
    ToolOperationRecord,
    TranscriptChunk,
    TranscriptHeadRecord,
    TranscriptOrigin,
    TranscriptSeekDimension,
    TranscriptSeekRecord,
    TranscriptSpanRef,
)
from ._step_message_content import NativeMessageRoot
from ._step_store import SqlStepStore
from ._task_events import _task_event_head
from ._task_summary import _TaskSummary
from ._plan import PersistenceDomain
from ._repository_common import (
    canonical_record_identity,
    project_record,
    record_state,
    restore_lease_fields,
)
from ._step_contracts import TOOL_ERROR_CODE_METADATA_KEY, AgentRunRecord, StepEvent
from .turns import validate_turn_records
from ._turn_snapshot import GENERIC_TURN_SNAPSHOT_KINDS, TURN_SNAPSHOT_KINDS, decode_turn_snapshot
from .captures import CAPTURE_RECORD_KINDS, capture_record_value, validate_capture_record
from .state import (
    StoredFact,
    StoredOperation,
    StoredRecord,
    operation_key,
    parent_key,
    record_key,
    scope_key,
    sortable_timestamp,
    stream_key,
)


_TURN_RECORD_KINDS = GENERIC_TURN_SNAPSHOT_KINDS | TURN_SNAPSHOT_KINDS


def _validate_turn_snapshot(records: tuple[StoredRecord, ...], *, namespace: str, tenant_id: str) -> None:
    old = any(value.kind in GENERIC_TURN_SNAPSHOT_KINDS for value in records)
    typed = any(value.kind in TURN_SNAPSHOT_KINDS for value in records)
    if typed:
        from ._turn_sql_schema import RUNTIME_TURN_SCOPE
        if any(value.kind in GENERIC_TURN_SNAPSHOT_KINDS and value.data.get("scope") == RUNTIME_TURN_SCOPE
               for value in records):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "generic_turn_snapshot_records_mixed_with_typed_authority",
                },
            )
        decode_turn_snapshot(records, namespace=namespace, tenant_id=tenant_id)
    if old:
        validate_turn_records(records, namespace=namespace, tenant_id=tenant_id)

_ALLOWED_RECORD_KINDS = {
    PersistenceDomain.CONVERSATION: frozenset(
        {
            "session",
            "session_turn_commit",
            "conversation_history",
            "conversation_index_node",
            "transcript_head",
            "transcript_seek",
            "context_projection",
            "agent_run",
            "model_interaction",
        }
    ),
    PersistenceDomain.EXECUTION: frozenset(
        {
            "budget_scope",
            "budget_model",
            "budget_tool",
            "execution",
            "execution_history_seal",
            "idempotency",
            "transcript_head",
            "transcript_seek",
            "context_projection",
            "agent_run",
            "model_interaction",
        }
    ),
    PersistenceDomain.MEMORY: frozenset({"memory"}),
    PersistenceDomain.ARTIFACT: frozenset({"artifact"}),
    PersistenceDomain.TASK: frozenset(
        {
            "task_graph",
            "task_admission",
            "task_submission",
            "task_submission_payload",
            "task_node_definition",
            "task_node_state",
            "task_result",
            "task_prepared_input",
            "input_capture",
            "task_graph_binding_capture",
        }
    ),
    PersistenceDomain.EVALUATION: frozenset({"evaluation", "idempotency", "evaluation_case", "evaluation_dataset", "evaluation_evidence", "evaluation_report", "evaluation_comparison", "evaluation_tombstone", "evaluation_content_tombstone", "evaluation_cleanup"}),
    PersistenceDomain.CHECKPOINT: frozenset(
        {
            "approval",
            "external_call",
            "tool_operation",
            "transcript_head",
            "transcript_seek",
            "context_projection",
            "agent_run",
            "model_interaction",
        }
    ),
}

_ARCHIVE_RECORD_KINDS = frozenset({
    "transcript_head", "transcript_seek", "context_projection", "agent_run", "model_interaction",
})
_ALLOWED_RECORD_KINDS[PersistenceDomain.TRACE] = _ARCHIVE_RECORD_KINDS
_ALLOWED_RECORD_KINDS[PersistenceDomain.EXECUTION] -= _ARCHIVE_RECORD_KINDS
_ALLOWED_RECORD_KINDS[PersistenceDomain.EXECUTION] |= _TURN_RECORD_KINDS


_RECORD_TYPES = {
    "budget_scope": BudgetUsage,
    "budget_model": BudgetModelReservation,
    "budget_tool": BudgetToolReservation,
    "session": SessionRecord,
    "conversation_history": ConversationHistoryRecord,
    "conversation_index_node": ConversationHistoryIndexNodeRecord,
    "transcript_head": TranscriptHeadRecord,
    "transcript_seek": TranscriptSeekRecord,
    "context_projection": ContextProjection,
    "execution": ExecutionRecord,
    "execution_history_seal": ExecutionHistorySealRecord,
    "idempotency": IdempotencyRecord,
    "memory": MemoryRecord,
    "artifact": ArtifactRecord,
    "evaluation": EvaluationRecord,
    "evaluation_tombstone": EvaluationTombstone,
    "evaluation_content_tombstone": EvaluationContentTombstone,
    "evaluation_cleanup": EvaluationCleanupRecord,
    "evaluation_case": EvaluationCaseRecord,
    "evaluation_dataset": EvaluationDatasetRecord,
    "evaluation_evidence": EvidenceBundle,
    "evaluation_report": EvaluationReport,
    "evaluation_comparison": ComparisonReport,
    "approval": ApprovalRecord,
    "external_call": ExternalCallRecord,
    "tool_operation": ToolOperationRecord,
    "task_graph": TaskGraphView,
    "task_admission": TaskGraphAdmission,
    "task_submission": TaskSubmissionRef,
    "task_submission_payload": TaskGraphSubmission,
    "task_node_definition": TaskNode,
    "task_node_state": TaskNodeView,
    "task_result": TaskResultRecord,
    "task_prepared_input": TaskPreparedInputRecord,
    "agent_run": AgentRunRecord,
    "model_interaction": ModelInteractionRecord,
}


def canonical_snapshot_indexes(
    *,
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    records: tuple[StoredRecord, ...],
    facts: tuple[StoredFact, ...],
    operations: tuple[StoredOperation, ...],
) -> Mapping[bytes, int]:
    """Rebuild derived snapshot indexes from their durable semantic owners."""
    _validate_turn_snapshot(records, namespace=namespace, tenant_id=tenant_id)
    _records_by_key, values = _decode_snapshot_records(domain, records)
    _validate_budget_projections(values)
    _validate_trace_events(domain, facts, values)
    try:
        sequences = _canonical_sequences(
            namespace,
            tenant_id,
            domain,
            facts,
            operations,
            values,
        )
    except (AIError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "snapshot_record_identity_decode_failed"},
        ) from error
    return sequences


def validate_snapshot_domain(
    *,
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    records: tuple[StoredRecord, ...],
    facts: tuple[StoredFact, ...],
    operations: tuple[StoredOperation, ...],
    sequences: Mapping[bytes, int],
) -> dict[bytes, _TaskSummary]:
    """Validate snapshot facts and derive summaries missing from archived Task graphs."""
    _validate_turn_snapshot(records, namespace=namespace, tenant_id=tenant_id)
    records_by_key, values = _decode_snapshot_records(domain, records)

    _validate_budget_projections(values)

    try:
        graph_parents = _task_graph_parents(
            namespace,
            tenant_id,
            domain,
            values,
        )
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "snapshot_domain_wire_decode_failed"},
        ) from error
    missing_summaries: dict[bytes, _TaskSummary] = {}
    if domain is PersistenceDomain.TASK:
        states_by_graph: dict[str, list[TaskNodeView]] = defaultdict(list)
        definitions_by_parent: dict[bytes | None, list[TaskNode]] = defaultdict(list)
        for record in records:
            value = values[record.key]
            if isinstance(value, TaskNodeView):
                states_by_graph[value.graph_id].append(value)
            elif record.kind == "task_node_definition":
                definitions_by_parent[record.parent_key].append(value)
        for record in records:
            if record.kind != "task_graph":
                continue
            graph = values[record.key]
            definition_parent = parent_key(namespace, tenant_id, domain.value, "task_node_definition", "graph", (graph.graph_id,))
            states = tuple(states_by_graph.get(graph.graph_id, ()))
            definitions = tuple(definitions_by_parent.get(definition_parent, ()))
            summary = _TaskSummary.read(record)
            if summary is None:
                missing_summaries[record.key] = _TaskSummary.build(states, definitions)
            else:
                summary.validate(states, definitions)
    _validate_trace_events(domain, facts, values)
    for record in records:
        if record.kind in _TURN_RECORD_KINDS:
            continue
        try:
            expected = _expected_record(
                namespace,
                tenant_id,
                domain,
                record,
                values[record.key],
                records_by_key,
                graph_parents,
            )
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "canonical_snapshot_record_decode_failed"},
            ) from error
        if not _same_physical_identity(record, expected):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "snapshot_record_physical_identity_mismatch"},
            )


    try:
        _validate_facts(
            namespace,
            tenant_id,
            domain,
            facts,
            records_by_key,
            values,
        )
        _validate_operations(namespace, tenant_id, domain, operations)
        expected_sequences = _canonical_sequences(
            namespace,
            tenant_id,
            domain,
            facts,
            operations,
            values,
        )
    except (AIError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "canonical_snapshot_sequence_decode_failed"},
        ) from error
    if dict(sequences) != dict(expected_sequences):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "snapshot_validation",
                "reason": "snapshot_sequences_differ_from_canonical_high_water",
            },
        )

    return missing_summaries

def validate_snapshot_references(
    records: Mapping[PersistenceDomain, tuple[StoredRecord, ...]],
    facts: Mapping[PersistenceDomain, tuple[StoredFact, ...]],
) -> None:
    """Validate cross-domain references against the snapshot's durable owners."""
    executions = {
        value.execution_id: value
        for record in records.get(PersistenceDomain.EXECUTION, ()) if record.kind == "execution"
        for value in (decode_execution_membership(record.data),)
    }
    sessions = {
        value.session_id: value
        for record in records.get(PersistenceDomain.CONVERSATION, ()) if record.kind == "session"
        for value in (_decode_enveloped_domain(record.data, SessionRecord),)
    }
    for record in records.get(PersistenceDomain.CONVERSATION, ()):
        if record.kind != "session_turn_commit":
            continue
        turn = decode_session_turn_commit(record.data)
        execution = executions.get(turn.execution_id)
        session = sessions.get(turn.session_id)
        if (execution is None or session is None or execution.completed_at is None
                or execution.session_id != turn.session_id or execution.parent_execution_id is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "session_turn_execution_or_session_missing_or_mismatched",
                },
            )

    transcript_heads: dict[tuple[PersistenceDomain, str], TranscriptHeadRecord] = {}
    interactions: list[ModelInteractionRecord] = []
    for domain, domain_records in records.items():
        for record in domain_records:
            if record.kind == "transcript_head":
                head = _decode_enveloped_domain(record.data, TranscriptHeadRecord)
                transcript_heads[domain, head.owner_id] = head
            elif record.kind == "model_interaction":
                interactions.append(_decode_enveloped_domain(record.data, ModelInteractionRecord))
    for interaction in interactions:
        for context in (interaction.request_context, interaction.response_context,
                        *(attempt.response_context for attempt in interaction.stream_attempts or ())):
            if context is None:
                continue
            for item in context.items:
                if not isinstance(item, TranscriptSpanRef):
                    continue
                head = transcript_heads.get((item.source_domain, item.owner_id))
                if head is None or item.end > head.message_count:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "snapshot_validation", "reason": "transcript_seek_range_exceeds_head"},
                    )

    budgets: dict[str, BudgetUsage] = {}
    for record in records.get(PersistenceDomain.EXECUTION, ()):
        if record.kind != "budget_scope":
            continue
        usage = _decode_enveloped_domain(record.data, BudgetUsage)
        if usage.scope_id in budgets:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "duplicate_budget_scope_projection"},
            )
        budgets[usage.scope_id] = usage

    for record in records.get(PersistenceDomain.TASK, ()):
        if record.kind == "task_admission":
            admission = _decode_enveloped_domain(record.data, TaskGraphAdmission)
        elif record.kind == "task_submission_payload":
            # Preparation captures a scope before persisting its payload;
            # read-only descriptions persist neither payload nor scope.
            admission = _decode_enveloped_domain(record.data, TaskGraphSubmission).admission
        else:
            continue
        if admission.budget_scope_id is None:
            continue
        usage = budgets.get(admission.budget_scope_id)
        if usage is None or usage.limits != admission.budget:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "admitted_budget_limits_missing_or_mismatched",
                },
            )


def _decode_snapshot_records(
    domain: PersistenceDomain,
    records: tuple[StoredRecord, ...],
) -> tuple[Mapping[bytes, StoredRecord], Mapping[bytes, object]]:
    records_by_key: dict[bytes, StoredRecord] = {}
    values: dict[bytes, object] = {}
    for record in records:
        if record.key in records_by_key:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "duplicate_snapshot_record_key"},
            )
        if record.kind not in _ALLOWED_RECORD_KINDS[domain]:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        records_by_key[record.key] = record
        values[record.key] = _decode_record(record)
    return records_by_key, values


def _decode_record(record: StoredRecord) -> object:
    if record.kind in CAPTURE_RECORD_KINDS:
        return capture_record_value(record)
    if record.kind in _TURN_RECORD_KINDS:
        return record
    if record.kind == "session_turn_commit":
        return decode_session_turn_commit(record.data)
    target = _RECORD_TYPES.get(record.kind)
    if target is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    transform = (
        (lambda payload: restore_lease_fields(payload, target))
        if target in {TaskNodeView, ToolOperationRecord}
        else None
    )
    value = _decode_enveloped_domain(
        record.data,
        target,
        payload_transform=transform,
    )
    if isinstance(value, (TaskNodeView, ToolOperationRecord)):
        try:
            value = replace(
                value,
                owner=record.lease_owner,
                fence=record.lease_fence,
                **({"lease_expires_at": record.lease_expires_at} if isinstance(value, TaskNodeView) else {}),
            )
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "snapshot_task_node_or_tool_receipt_fields_invalid",
                },
            ) from error
    return value


def _validate_trace_events(
    domain: PersistenceDomain, facts: tuple[StoredFact, ...], values: Mapping[bytes, object],
) -> None:
    from ._trace_event_store import history_identities

    if domain is not PersistenceDomain.TRACE:
        return
    identities: set[tuple[str, str, str]] = set()
    for fact in facts:
        if fact.kind != "step_event":
            continue
        run = values.get(fact.owner_key)
        event = _decode_enveloped_domain(fact.data, StepEvent)
        if (not isinstance(run, AgentRunRecord) or event.agent_run_id != run.agent_run_id
                or fact.state != event.event_type or fact.subject_id is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "trace_event_agent_run_or_fact_metadata_mismatch",
                },
            )
        for family, identity in history_identities(event):
            key = (run.agent_run_id, family, identity)
            if key in identities:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "duplicate_trace_event_identity"},
                )
            identities.add(key)


def _task_graph_parents(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    values: Mapping[bytes, object],
) -> Mapping[bytes, str]:
    if domain is not PersistenceDomain.TASK:
        return {}
    result: dict[bytes, str] = {}
    for value in values.values():
        if not isinstance(value, (TaskGraphView, TaskGraphAdmission)):
            continue
        digest = parent_key(
            namespace,
            tenant_id,
            domain.value,
            "task_node_definition",
            "graph",
            (value.graph_id,),
        )
        previous = result.get(digest)
        if previous is not None and previous != value.graph_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_graph_child_has_multiple_parents"},
            )
        result[digest] = value.graph_id
    return result


def _expected_record(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    record: StoredRecord,
    value: object,
    records: Mapping[bytes, StoredRecord],
    graph_parents: Mapping[bytes, str],
) -> StoredRecord:
    kind = record.kind
    if kind in CAPTURE_RECORD_KINDS:
        validate_capture_record(record, namespace=namespace, tenant_id=tenant_id)
        return record
    if kind == "session_turn_commit":
        return _expected_session_turn_commit(
            namespace,
            tenant_id,
            domain,
            record,
            value,
            records,
        )

    identity = _record_identity(kind, value, record, graph_parents)
    scope: bytes | None = None
    parent: bytes | None = None
    state = record_state(value)
    sort_key: bytes | None = None

    if isinstance(value, BudgetModelReservation):
        _require_anchor(namespace, tenant_id, domain, records, "budget_scope", value.scope_id)
        scope = scope_key(namespace, tenant_id, domain.value, kind, "budget", (value.scope_id,))
        state = value.status
    elif isinstance(value, BudgetToolReservation):
        _require_anchor(namespace, tenant_id, domain, records, "budget_scope", value.scope_id)
    elif isinstance(value, ExecutionRecord) and value.budget_scope_id is not None:
        _require_anchor(namespace, tenant_id, domain, records, "budget_scope", value.budget_scope_id)
    elif isinstance(value, TaskGraphView):
        state = value.status.value
    elif isinstance(value, ExecutionHistorySealRecord):
        _require_anchor(
            namespace, tenant_id, domain, records, "execution", value.execution_id
        )
    elif isinstance(value, ConversationHistoryRecord):
        _require_anchor(
            namespace, tenant_id, domain, records, "session", value.session_id
        )
    elif isinstance(value, TaskSubmissionRef):
        if (
            value.namespace != namespace or value.tenant_id != tenant_id
            or record.state not in {"prepared", "admitted", "cancelled"}
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_submission_identity_or_state_invalid"},
            )
        state = record.state
        if state == "prepared":
            _require_anchor(
                namespace, tenant_id, domain, records,
                "task_submission_payload", value.graph_id,
            )
        elif state == "admitted" or record_key(
            namespace, tenant_id, domain.value, "task_graph", (value.graph_id,),
        ) in records:
            _require_anchor(
                namespace, tenant_id, domain, records, "task_graph", value.graph_id,
            )
            _require_anchor(
                namespace, tenant_id, domain, records, "task_admission", value.graph_id,
            )
    elif isinstance(value, TaskGraphSubmission):
        if value.namespace != namespace or value.admission.principal.tenant_id != tenant_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "task_graph_submission_namespace_or_tenant_mismatch",
                },
            )
        key = record_key(
            namespace, tenant_id, domain.value, "task_submission", (value.graph.graph_id,),
        )
        head = records.get(key)
        if head is None or head.state != "prepared" or _decode_record(head) != value.ref:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "prepared_task_submission_head_missing_or_mismatched",
                },
            )
    elif isinstance(value, TaskGraphAdmission):
        if value.principal.tenant_id != tenant_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_graph_admission_tenant_mismatch"},
            )
        _require_anchor(
            namespace, tenant_id, domain, records, "task_graph", value.graph_id
        )
        head = records.get(record_key(
            namespace, tenant_id, domain.value, "task_submission", (value.graph_id,),
        ))
        if (head is None or head.state not in {"admitted", "cancelled"}
                or _decode_record(head) != TaskSubmissionRef.from_admission(namespace, value)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "admitted_task_submission_head_missing_or_mismatched",
                },
            )
        scope = scope_key(
            namespace,
            tenant_id,
            domain.value,
            kind,
            "recoverable",
            ("graphs",),
        )
    elif isinstance(value, TaskNode):
        if record.parent_key is None or record.parent_key not in graph_parents:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_node_parent_graph_not_registered"},
            )
        parent = record.parent_key
        if any(
            reference.namespace != namespace or reference.tenant_id != tenant_id
            for reference in value.input_refs.values()
            if isinstance(reference, TaskResultRef)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_node_input_reference_outside_scope"},
            )
    elif isinstance(value, TaskNodeView):
        _require_anchor(
            namespace, tenant_id, domain, records, "task_graph", value.graph_id
        )
    elif isinstance(value, TaskResultRecord):
        _require_anchor(
            namespace, tenant_id, domain, records, "task_graph", value.graph_id
        )
        scope = scope_key(
            namespace,
            tenant_id,
            domain.value,
            kind,
            "graph",
            (value.graph_id,),
        )
        parent = parent_key(
            namespace,
            tenant_id,
            domain.value,
            kind,
            "graph",
            (value.graph_id,),
        )
    elif isinstance(value, TaskPreparedInputRecord):
        _require_anchor(
            namespace, tenant_id, domain, records, "task_graph", value.graph_id
        )
        admission_key = record_key(
            namespace,
            tenant_id,
            domain.value,
            "task_admission",
            (value.graph_id,),
        )
        admission_record = records.get(admission_key)
        if admission_record is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "prepared_task_input_admission_missing"},
            )
        admission = _decode_record(admission_record)
        if (
            not isinstance(admission, TaskGraphAdmission)
            or admission.initial_request_digest != value.admission_digest
            or value.tenant_id != tenant_id
            or any(
                reference.namespace != namespace
                or reference.tenant_id != tenant_id
                for _name, reference in value.source_refs
            )
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "prepared_task_input_admission_digest_or_scope_mismatch",
                },
            )
        parent = parent_key(
            namespace,
            tenant_id,
            domain.value,
            kind,
            "graph",
            (value.graph_id,),
        )
    elif isinstance(value, TranscriptHeadRecord):
        if (
            value.owner_domain.value != domain.value
            or value.pending is not None and value.pending.source_domain is not domain
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "transcript_head_or_pending_payload_wrong_domain",
                },
            )
        anchor_kind = (
            "conversation_history"
            if domain is PersistenceDomain.CONVERSATION
            else "agent_run"
        )
        _require_anchor(
            namespace, tenant_id, domain, records, anchor_kind, value.owner_id
        )
    elif isinstance(value, TranscriptSeekRecord):
        if value.dimension is not TranscriptSeekDimension.MESSAGE:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "transcript_seek_dimension_not_message"},
            )
        parent = record_key(
            namespace,
            tenant_id,
            domain.value,
            "transcript_head",
            (value.owner_id,),
        )
        if parent not in records:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "transcript_seek_parent_record_missing"},
            )
        sort_key = f"b:{value.block_start:020d}".encode("ascii")
    elif isinstance(value, ContextProjection):
        agent_run_id = identity[0]
        if not agent_run_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "context_projection_agent_run_id_missing"},
            )
        identity = (agent_run_id,)
        parent = record_key(
            namespace,
            tenant_id,
            domain.value,
            "transcript_head",
            (agent_run_id,),
        )
        anchor_kind = "conversation_history" if domain is PersistenceDomain.CONVERSATION else "agent_run"
        _require_anchor(namespace, tenant_id, domain, records, anchor_kind, agent_run_id)
        if parent not in records:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "context_projection_parent_record_missing"},
            )
        sort_key = agent_run_id.encode("ascii")
    elif isinstance(value, ModelInteractionRecord):
        value.validate_storage_domain(domain)
        _require_anchor(
            namespace, tenant_id, domain, records, "agent_run", value.agent_run_id
        )
        parent = record_key(
            namespace, tenant_id, domain.value, "agent_run", (value.agent_run_id,)
        )
        sort_key = f"m:{value.model_request_seq:020d}".encode("ascii")
        state = value.status
    elif isinstance(value, AgentRunRecord):
        if value.agent_conversation_id is not None:
            scope = scope_key(
                namespace,
                tenant_id,
                domain.value,
                kind,
                "conversation",
                (value.agent_conversation_id,),
            )
        if value.parent_agent_run_id is not None:
            parent = parent_key(
                namespace,
                tenant_id,
                domain.value,
                kind,
                "parent",
                (value.parent_agent_run_id,),
            )
        sort_key = sortable_timestamp(value.started_at, record.key)
    elif isinstance(value, MemoryRecord):
        path = value.metadata.get("path")
        if not isinstance(path, str) or not path or not path.isascii():
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "memory_record_path_invalid"},
            )
        sort_key = path.encode("ascii")

    return project_record(
        namespace=namespace,
        tenant_id=tenant_id,
        domain=domain,
        kind=kind,
        identity=identity,
        value=value,
        scope=scope,
        parent=parent,
        state=state,
        sort_key=sort_key,
        storage_revision=record.storage_revision,
    )

def _record_identity(
    kind: str,
    value: object,
    record: StoredRecord,
    graph_parents: Mapping[bytes, str],
) -> tuple[str, ...]:
    if isinstance(value, BudgetUsage):
        return (value.scope_id,)
    if isinstance(value, BudgetModelReservation):
        return (value.scope_id, value.request_id)
    if isinstance(value, BudgetToolReservation):
        return (value.scope_id, value.call_id)
    if isinstance(value, ConversationHistoryRecord):
        return (value.history_id,)
    if isinstance(value, ConversationHistoryIndexNodeRecord):
        return (value.node_id,)
    if isinstance(value, ExecutionHistorySealRecord):
        return (value.execution_id,)
    if isinstance(value, (TaskGraphAdmission, TaskSubmissionRef)):
        return (value.graph_id,)
    if isinstance(value, TaskGraphSubmission):
        return (value.graph.graph_id,)
    if isinstance(value, TaskNode):
        graph_id = (
            None
            if record.parent_key is None
            else graph_parents.get(record.parent_key)
        )
        if graph_id is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_node_graph_id_missing"},
            )
        return (graph_id, value.node_id)
    if isinstance(value, TaskResultRecord):
        return (value.graph_id, value.node_id)
    if isinstance(value, TaskPreparedInputRecord):
        return (value.graph_id, value.node_id)
    if isinstance(value, TranscriptHeadRecord):
        return (value.owner_id,)
    if isinstance(value, TranscriptSeekRecord):
        return (value.owner_id, value.dimension.value, str(value.block_start))
    if isinstance(value, ModelInteractionRecord):
        return (value.agent_run_id, str(value.model_request_seq))
    if isinstance(value, AgentRunRecord):
        return (value.agent_run_id,)
    if isinstance(value, ContextProjection):
        try:
            return (record.sort_key.decode("ascii"),)
        except UnicodeError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "context_projection_identifier_not_ascii"},
            ) from error
    try:
        return canonical_record_identity(kind, value)
    except TypeError as error:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED) from error


def _validate_budget_projections(values: Mapping[bytes, object]) -> None:
    scopes = {value.scope_id: value for value in values.values() if isinstance(value, BudgetUsage)}
    observed = {scope_id: BudgetUsage(scope_id, value.limits) for scope_id, value in scopes.items()}
    for value in values.values():
        if not isinstance(value, (BudgetModelReservation, BudgetToolReservation)):
            continue
        usage = observed.get(value.scope_id)
        if usage is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "budget_usage_scope_missing_for_projection"},
            )
        if isinstance(value, BudgetModelReservation):
            usage = replace(
                usage, model_requests=usage.model_requests + 1,
                total_tokens=usage.total_tokens + (0 if value.total_tokens is None else value.total_tokens),
                in_flight_model_requests=usage.in_flight_model_requests + int(value.status == "in_flight"),
                unknown_model_requests=usage.unknown_model_requests + int(value.status == "unknown"),
            )
        else:
            usage = replace(usage, tool_calls=usage.tool_calls + 1)
        observed[value.scope_id] = usage
    if observed != scopes:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "budget_usage_scope_capture_mismatch"},
        )

def _expected_session_turn_commit(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    record: StoredRecord,
    value: object,
    records: Mapping[bytes, StoredRecord],
) -> StoredRecord:
    commit = cast(SessionTurnCommit, value)
    session_id = commit.session_id
    turn_seq = commit.turn_seq
    _require_anchor(
        namespace, tenant_id, domain, records, "session", session_id
    )
    key = record_key(
        namespace, tenant_id, domain.value, "session_turn_commit", (session_id, str(turn_seq))
    )
    return StoredRecord(
        key,
        scope_key(
            namespace,
            tenant_id,
            domain.value,
            "session_turn_commit",
            "session",
            (session_id,),
        ),
        None,
        "session_turn_commit",
        key,
        None,
        record.storage_revision,
        None,
        0,
        None,
        record.data,
    )


def _require_anchor(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    records: Mapping[bytes, StoredRecord],
    kind: str,
    identity: str,
) -> None:
    key = record_key(namespace, tenant_id, domain.value, kind, (identity,))
    if key not in records:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "referenced_anchor_record_missing"},
        )


def _same_physical_identity(left: StoredRecord, right: StoredRecord) -> bool:
    return (
        left.key == right.key
        and left.scope_key == right.scope_key
        and left.parent_key == right.parent_key
        and left.subject_id == right.subject_id
        and left.kind == right.kind
        and left.sort_key == right.sort_key
        and left.state == right.state
        and left.storage_revision == right.storage_revision
        and left.lease_owner == right.lease_owner
        and left.lease_fence == right.lease_fence
        and left.lease_expires_at == right.lease_expires_at
    )


def _validate_facts(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    facts: tuple[StoredFact, ...],
    records: Mapping[bytes, StoredRecord],
    values: Mapping[bytes, object],
) -> None:
    previous_stream: bytes | None = None
    previous_sequence = 0
    previous_owner: object | None = None
    previous_fact: StoredFact | None = None
    fact_owners: set[bytes] = set()
    transcript_owners: set[bytes] = set()
    current_pending_owners: set[bytes] = set()
    pending_keys: set[str] = set()
    for fact in facts:
        if previous_stream is None or fact.stream_key > previous_stream:
            if previous_owner is not None and previous_fact is not None:
                _validate_fact_high_water(previous_owner, previous_sequence, previous_fact, records[previous_fact.owner_key])
            if fact.sequence != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "fact_stream_first_sequence_not_one"},
                )
            previous_stream = fact.stream_key
            previous_sequence = 1
            pending_keys.clear()
        elif fact.stream_key == previous_stream:
            if fact.sequence != previous_sequence + 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "fact_stream_sequence_gap_or_duplicate"},
                )
            previous_sequence = fact.sequence
        else:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "fact_rows_not_in_stream_order"},
            )
        owner = values.get(fact.owner_key)
        if fact.owner_key not in records or owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "fact_owner_record_missing"},
            )
        if fact.stream_key != _fact_stream(namespace, tenant_id, domain, fact, owner):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "fact_stream_key_disagrees_with_owner"},
            )
        if isinstance(owner, AgentRunRecord) and fact.kind == "step_checkpoint":
            checkpoint = _decode_enveloped_domain(fact.data, StoredAgentRunCheckpoint)
            transcript_owner_id = (
                owner.metadata.get("history_id") or owner.agent_run_id
                if domain is PersistenceDomain.CONVERSATION else owner.agent_run_id
            )
            head_key = record_key(
                namespace, tenant_id, domain.value, "transcript_head", (transcript_owner_id,),
            )
            head = values.get(head_key)
            if (
                checkpoint.agent_run_id != owner.agent_run_id
                or checkpoint.state != fact.state
                or not isinstance(head, TranscriptHeadRecord)
                or checkpoint.transcript_message_count > head.message_count
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "snapshot_validation",
                        "reason": "checkpoint_run_state_or_transcript_head_mismatch",
                    },
                )
        if isinstance(owner, TranscriptHeadRecord):
            if fact.kind == "transcript_chunk":
                transcript_owners.add(fact.owner_key)
            elif fact.kind == "transcript_pending_part":
                key = cast(str, decode_envelope(fact.data).value["pending_key"])
                if key in pending_keys:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "snapshot_validation",
                            "reason": "duplicate_pending_transcript_part_key",
                        },
                    )
                pending_keys.add(key)
                chunk = _decode_enveloped_domain(fact.data, TranscriptChunk)
                if chunk.first_message_index == owner.message_count:
                    current_pending_owners.add(fact.owner_key)
        previous_owner = owner
        previous_fact = fact
        fact_owners.add(fact.owner_key)

    if previous_owner is not None and previous_fact is not None:
        _validate_fact_high_water(previous_owner, previous_sequence, previous_fact, records[previous_fact.owner_key])

    for owner_key, owner in values.items():
        if isinstance(owner, TaskGraphView) and owner_key not in fact_owners:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "task_graph_event_stream_missing"},
            )
        if isinstance(owner, ExecutionRecord) and owner_key not in fact_owners and owner.event_seq != 0:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "execution_event_stream_missing"},
            )
        if isinstance(owner, TranscriptHeadRecord):
            if owner.chunk_count != 0 and owner_key not in transcript_owners:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "transcript_chunk_stream_missing"},
                )
            if owner.pending_part_count != 0 and owner_key not in current_pending_owners:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "pending_transcript_part_stream_missing"},
                )


def _validate_fact_high_water(owner: object, sequence: int, fact: StoredFact, record: StoredRecord) -> None:
    if isinstance(owner, TaskGraphView) and _task_event_head(record) != sequence:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "task_graph_event_high_water_mismatch"},
        )
    if isinstance(owner, ExecutionRecord) and owner.event_seq != sequence:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "snapshot_validation", "reason": "execution_event_high_water_mismatch"},
        )
    if isinstance(owner, TranscriptHeadRecord):
        if fact.kind == "transcript_chunk" and owner.chunk_count != sequence:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "transcript_chunk_high_water_mismatch"},
            )
        if fact.kind == "transcript_pending_part":
            chunk = _decode_enveloped_domain(fact.data, TranscriptChunk)
            if chunk.first_message_index == owner.message_count and owner.pending_part_count != sequence:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "snapshot_validation",
                        "reason": "pending_transcript_part_high_water_mismatch",
                    },
                )


def _fact_stream(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    fact: StoredFact,
    owner: object,
) -> bytes:
    relation, value = _fact_storage_identity(domain, fact, owner)
    if isinstance(owner, TranscriptHeadRecord):
        chunk = _decode_enveloped_domain(fact.data, TranscriptChunk)
        scope_matches = (
            chunk.content.store_key == SqlStepStore.scope_key(namespace=namespace, tenant_id=tenant_id)
            if isinstance(chunk.content, NativeMessageRoot)
            else chunk.content.content_scope == archive_content_scope(namespace, tenant_id)
        )
        if not scope_matches or chunk.content.count != chunk.message_count:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "transcript_chunk_content_scope_or_count_mismatch",
                },
            )
    return stream_key(
        namespace,
        tenant_id,
        domain.value,
        relation,
        value,
    )


def _fact_storage_identity(
    domain: PersistenceDomain,
    fact: StoredFact,
    owner: object,
) -> tuple[str, tuple[str, ...]]:
    if isinstance(owner, ExecutionRecord):
        return "execution", (owner.execution_id,)
    if isinstance(owner, SessionRecord):
        if fact.kind != "session_turn":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "session_fact_not_session_turn"},
            )
        if (
            set(fact.data) != {"version", "execution_id"}
            or isinstance(fact.data.get("version"), bool)
            or not isinstance(fact.data.get("version"), int)
            or fact.data.get("version") != 1
            or not isinstance(fact.data.get("execution_id"), str)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "session_turn_fact_wire_fields_invalid"},
            )
        execution_id = cast(str, fact.data["execution_id"])
        if fact.subject_id != execution_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "session_turn_fact_execution_subject_mismatch",
                },
            )
        return "session_turn", (owner.session_id,)
    if isinstance(owner, TranscriptHeadRecord):
        if fact.kind == "transcript_pending_part":
            chunk = _decode_enveloped_domain(fact.data, TranscriptChunk)
            key = decode_envelope(fact.data).value.get("pending_key")
            if (
                not isinstance(key, str) or not key
                or chunk.owner_id != owner.owner_id
                or chunk.first_message_index > owner.message_count
                or chunk.message_count != 1
                or chunk.origin is not TranscriptOrigin.RAW
                or fact.subject_id is not None
                or fact.state is not None
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "snapshot_validation",
                        "reason": "pending_transcript_part_identity_or_shape_invalid",
                    },
                )
            return "transcript_pending_parts", (owner.owner_id, str(chunk.first_message_index))
        if fact.kind != "transcript_chunk":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "transcript_fact_kind_invalid"},
            )
        chunk = _decode_enveloped_domain(fact.data, TranscriptChunk)
        if chunk.owner_id != owner.owner_id or fact.state != chunk.origin.value:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "transcript_chunk_fact_owner_or_origin_mismatch",
                },
            )
        relation = (
            "history_transcript"
            if domain is PersistenceDomain.CONVERSATION
            else "run_transcript"
        )
        return relation, (owner.owner_id,)
    if isinstance(owner, AgentRunRecord):
        relation = {
            "step_event": "event",
            "step_checkpoint": "checkpoint",
        }.get(fact.kind)
        if relation is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "agent_run_fact_relation_unknown"},
            )
        return relation, (owner.agent_run_id,)
    if isinstance(owner, TaskGraphView):
        return "task_event", (owner.graph_id,)
    raise AIError(
        ErrorCode.STORAGE_INTEGRITY_ERROR,
        safe_details={"phase": "snapshot_validation", "reason": "fact_owner_kind_unsupported"},
    )


def _canonical_sequences(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    facts: tuple[StoredFact, ...],
    operations: tuple[StoredOperation, ...],
    values: Mapping[bytes, object],
) -> Mapping[bytes, int]:
    sequences: dict[bytes, int] = {}
    interactions: dict[str, dict[int, ModelInteractionRecord]] = {}
    for value in values.values():
        if isinstance(value, ModelInteractionRecord):
            admitted = interactions.setdefault(value.agent_run_id, {})
            if value.model_request_seq in admitted:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "snapshot_validation", "reason": "duplicate_model_request_sequence"},
                )
            admitted[value.model_request_seq] = value
    for agent_run_id, admitted in interactions.items():
        if set(admitted) != set(range(1, len(admitted) + 1)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "model_request_sequences_not_contiguous"},
            )
        key = stream_key(
            namespace, tenant_id, domain.value, "interaction", (agent_run_id,)
        )
        sequences[key] = len(admitted)
    for fact in facts:
        owner = values.get(fact.owner_key)
        if owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "model_interaction_owner_record_missing"},
            )
        if isinstance(owner, (ExecutionRecord, TaskGraphView)) or fact.kind == "transcript_pending_part":
            continue
        relation, value = _fact_storage_identity(domain, fact, owner)
        key = stream_key(
            namespace,
            tenant_id,
            domain.value,
            relation,
            value,
        )
        sequences[key] = max(sequences.get(key, 0), fact.sequence)

    for operation in operations:
        value = _decode_enveloped_domain(operation.data, OperationLedgerInput)
        if value.tenant_id != tenant_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "tool_operation_tenant_mismatch"},
            )
        key = stream_key(
            namespace,
            tenant_id,
            domain.value,
            "operation",
            [value.resource_kind.value, value.resource_id],
        )
        sequences[key] = max(sequences.get(key, 0), operation.sequence)
    return sequences

def _validate_operations(
    namespace: str,
    tenant_id: str,
    domain: PersistenceDomain,
    operations: tuple[StoredOperation, ...],
) -> None:
    positions: set[tuple[bytes, int]] = set()
    for operation in operations:
        value = _decode_enveloped_domain(operation.data, OperationLedgerInput)
        try:
            expected_key = operation_key(namespace, tenant_id, domain.value, value.operation_id)
        except (AIError, TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "snapshot_validation", "reason": "snapshot_operation_payload_decode_failed"},
            ) from error
        expected_stream = stream_key(
            namespace,
            tenant_id,
            domain.value,
            "operation",
            [value.resource_kind.value, value.resource_id],
        )
        position = (operation.stream_key, operation.sequence)
        if (
            value.tenant_id != tenant_id
            or operation.key != expected_key
            or operation.stream_key != expected_stream
            or operation.state != value.status.value
            or operation.compactable != value.compactable
            or operation.sequence < 1
            or position in positions
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "snapshot_validation",
                    "reason": "snapshot_operation_index_or_lifecycle_mismatch",
                },
            )
        positions.add(position)


__all__ = [
    "canonical_snapshot_indexes", "validate_snapshot_domain", "validate_snapshot_references",
]
