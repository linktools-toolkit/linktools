#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""An invocation's bounded view of already-delivered attachment references."""

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturn, ToolReturnPart, UserPromptPart

from ..errors import AIError, ErrorCode
from ._attachment_completion import attachment_completion_groups, request_attachment_completion
from ._input import model_input_content
from ._referenced_content import ReferencedContent
from ._user_content_codec import RetiredReferencedContent


@dataclass(frozen=True, slots=True, repr=False)
class AttachmentScope:
    """Host-side attachment access. References never bypass provider authorization."""

    execution_id: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    run_id: str | None = None
    _messages: Sequence[ModelMessage] = ()
    _frontier: int = 0

    @property
    def recent_references(self) -> tuple[ReferencedContent, ...]:
        """Return up to two reusable file references, most recent first, without I/O."""
        completed: set[str] = set()
        pending_completions: set[str] = set()
        found: list[ReferencedContent] = []
        delivered = False
        for index in range(self._frontier - 1, -1, -1):
            message = self._messages[index]
            if self.run_id is not None and message.run_id is not None and message.run_id != self.run_id:
                break
            if isinstance(message, ModelResponse):
                delivered = delivered or message.state == "complete"
                completed.update(pending_completions)
                pending_completions.clear()
                continue
            if not delivered or not isinstance(message, ModelRequest):
                continue
            ends_turn = False
            for part in reversed(message.parts):
                if isinstance(part, UserPromptPart):
                    # Native tool content may be carried in a UserPromptPart of the same run.
                    ends_turn = message.run_id is None
                    if message.run_id != self.run_id:
                        continue
                elif isinstance(part, ToolReturnPart) and part.outcome == "success":
                    # A recovered tool batch can span several adjacent request messages.
                    # Do not apply its completions to its own siblings.
                    pending_completions.update(attachment_completion_groups(part, self.execution_id))
                else:
                    continue
                for item in reversed(model_input_content(part)):
                    ref = item.reference if isinstance(item, RetiredReferencedContent) else item
                    if (not isinstance(ref, ReferencedContent) or ref.representation != "binary"
                            or ref.attachment_group in completed):
                        continue
                    if ref.origin is not None and ref.origin.execution_id != self.execution_id:
                        continue
                    if isinstance(part, ToolReturnPart) and ref.origin is None:
                        continue
                    found.append(copy(ref))
                    if len(found) == 2:
                        return tuple(found)
            if ends_turn:
                break
        return tuple(found)

    def close_reuse_group(self, group: str, *, result: object) -> ToolReturn:
        """Close earlier references for reuse when this tool result commits."""
        if self.tool_call_id is None or self.tool_name is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "reason": "attachment_completion_requires_tool_invocation",
            })
        return request_attachment_completion(
            group, result, execution_id=self.execution_id,
            tool_call_id=self.tool_call_id, tool_name=self.tool_name,
        )
