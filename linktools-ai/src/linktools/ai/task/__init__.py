#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic TaskGraph contracts and local scheduling."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

from ._capture import TaskInvocationInputRef, TaskGraphCaptureRef, TaskGraphTemplateRef
from ._invocation_input import TaskInvocationInputContract, TaskDependencyCapture, TaskGraphTemplate
from ._definitions import Task, TaskExpansionContext, TaskExpander, TaskExpanderRef, TaskRef
from ._event import TaskEvent, TaskEventType
from ._graph import CancelGraphRequest, RecoverGraphRequest, TaskDependencyResult, TaskGraph, TaskGraphAdmission, TaskGraphHandle, TaskGraphInfo, TaskGraphInspection, TaskGraphLaunch, TaskGraphLimits, TaskGraphRequest, TaskGraphResult, TaskGraphState, TaskGraphView, TaskInputSupplyRequest, TaskLease, TaskNode, TaskNodeInfo, TaskNodeInspection, TaskNodeResult, TaskNodeView, TaskResultRecord, TaskResultRef, TaskNodeResultRef, TaskStatus, TaskTerminalRecord, normalize_retry_delay_seconds, normalize_timeout_seconds
from ._handler import TaskBindingContract, TaskArtifactPublisher, TaskDependency, TaskDependencyState, TaskEffectResolution, TaskNodeContext
from ._runner import TaskNodeInvocation, TaskNodeRunControl, TaskNodeRunError, TaskNodeRunner, TaskNodeRunResult
from ._service import TaskBoundExecutionRecovery, TaskEffectResolutionRequest, TaskGraphLauncher, TaskGraphQueryService, TaskGraphService
from ._submission import TaskGraphSubmission, TaskSubmissionCancellation, TaskSubmissionRef, TaskSubmissionResult
from ._agent_node import AgentTaskNode
if TYPE_CHECKING:
    from ._api import open_local_task_graph_service
    from ._local import LocalTaskGraphLauncher
    from ._metrics import TaskMetricProjector
    from ._service_impl import DefaultTaskGraphService, TaskPersistence

__all__ = ['AgentTaskNode', 'CancelGraphRequest', 'DefaultTaskGraphService', 'LocalTaskGraphLauncher', 'RecoverGraphRequest', 'Task', 'TaskArtifactPublisher', 'TaskBindingContract', 'TaskBoundExecutionRecovery', 'TaskDependency', 'TaskDependencyCapture', 'TaskDependencyResult', 'TaskDependencyState', 'TaskEffectResolution', 'TaskEffectResolutionRequest', 'TaskEvent', 'TaskEventType', 'TaskExpander', 'TaskExpanderRef', 'TaskExpansionContext', 'TaskGraph', 'TaskGraphAdmission', 'TaskGraphCaptureRef', 'TaskGraphHandle', 'TaskGraphInfo', 'TaskGraphInspection', 'TaskGraphLaunch', 'TaskGraphLauncher', 'TaskGraphLimits', 'TaskGraphQueryService', 'TaskGraphRequest', 'TaskGraphResult', 'TaskGraphService', 'TaskGraphState', 'TaskGraphSubmission', 'TaskGraphTemplate', 'TaskGraphTemplateRef', 'TaskGraphView', 'TaskInputSupplyRequest', 'TaskInvocationInputContract', 'TaskInvocationInputRef', 'TaskLease', 'TaskMetricProjector', 'TaskNode', 'TaskNodeContext', 'TaskNodeInfo', 'TaskNodeInspection', 'TaskNodeInvocation', 'TaskNodeResult', 'TaskNodeResultRef', 'TaskNodeRunControl', 'TaskNodeRunError', 'TaskNodeRunResult', 'TaskNodeRunner', 'TaskNodeView', 'TaskPersistence', 'TaskRef', 'TaskResultRecord', 'TaskResultRef', 'TaskStatus', 'TaskSubmissionCancellation', 'TaskSubmissionRef', 'TaskSubmissionResult', 'TaskTerminalRecord', 'normalize_retry_delay_seconds', 'normalize_timeout_seconds', 'open_local_task_graph_service']

_EXPORT_MODULES = {
    "open_local_task_graph_service": "._api",
    "LocalTaskGraphLauncher": "._local",
    "TaskMetricProjector": "._metrics",
    "DefaultTaskGraphService": "._service_impl",
    "TaskPersistence": "._service_impl",
}

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
