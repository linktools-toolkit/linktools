#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical execution input and workspace file materialization."""

import binascii
import hashlib
import json
import mimetypes
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias, cast

from linktools.core import environ
from pydantic_ai.messages import BinaryContent, UserContent

from ..core import (
    JsonValue,
    PromptLimits,
    WorkspaceFileInput,
    canonical_json_bytes,
    normalize_json_value,
)
from ..errors import AIError, ErrorCode
from ..storage import ObjectRef, ObjectStore, StoredPayload
from ..workspace import normalize_workspace_input_path
from ..model.attachments import read_attachment_value, store_attachment_payload
from ..model.messages import binary_attachment_text, input_attachment_views, is_binary_attachment_text
from ..persistence import PersistenceDomain
from ..model import (
    capture_plain_text_input,
    ReferencedContent,
    CanonicalUserInput,
    MaterializedUserContent,
    UserPromptInput,
    normalize_input_files,
    validate_user_content,
    validate_user_input,
)
from ..model.messages import (
    UnsupportedUserContentKind, decode_user_content_item, encode_user_content_item,
)

if TYPE_CHECKING:
    from ..persistence.objects import ObjectKeyFactory
    from ..execution import StoredUserInput

_TEXT_CODEC = "text"
_USER_CONTENT_CODEC = "user-content-v1"
_UserPromptInput = UserPromptInput
DraftPrompt: TypeAlias = JsonValue
TaskPrompt: TypeAlias = JsonValue
_logger = environ.get_logger("ai.runtime.input")


@dataclass(frozen=True, slots=True)
class InputIntent:
    """The replay identity of an input before any file body is read."""

    prompt: DraftPrompt
    files: tuple[str, ...]

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            canonical_json_bytes(
                {
                    "version": 1,
                    "prompt": self.prompt,
                    "files": list(self.files),
                }
            )
        ).hexdigest()


def input_intent(
    value: _UserPromptInput, files: Sequence[str],
) -> InputIntent:
    canonical = validate_user_input(value)
    normalized_files = normalize_input_files(files)
    return InputIntent(_draft_prompt(canonical), normalized_files)


def task_prompt_draft(value: _UserPromptInput) -> TaskPrompt:
    """Encode a construction draft; attachment bodies are materialized at admission."""
    canonical = validate_user_input(value)
    if isinstance(canonical, str):
        return {"kind": "text", "text": canonical}
    if any(isinstance(item, (BinaryContent, WorkspaceFileInput)) for item in canonical):
        return {
            "kind": "task-user-content-v1",
            "intent": _draft_prompt(canonical),
            "items": [_encode_task_prompt_item(item) for item in canonical],
        }
    return {
        "kind": "pydantic-user-content-v1",
        "value": encode_user_content(canonical),
    }


def decode_user_content_payload(value: Mapping[str, JsonValue]) -> tuple[UserContent, ...]:
    return _decode_user_content(cast(dict[str, JsonValue], value))


def decode_task_prompt_draft(value: Mapping[str, JsonValue]) -> CanonicalUserInput:
    """Decode the construction-state prompt used by an Agent task node."""
    kind = value.get("kind")
    if kind == "text":
        if set(value) != {"kind", "text"} or not isinstance(value.get("text"), str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_prompt_draft_decode", "reason": "text_payload_invalid"},
            )
        return cast(str, value["text"])
    if kind == "pydantic-user-content-v1":
        if set(value) != {"kind", "value"} or not isinstance(value.get("value"), Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_prompt_draft_decode", "reason": "pydantic_content_payload_invalid"},
            )
        return decode_user_content_payload(
            cast(Mapping[str, JsonValue], value["value"])
        )
    if kind != "task-user-content-v1":
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    items = value.get("items")
    if set(value) != {"kind", "items", "intent"} or not isinstance(items, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_prompt_draft_decode", "reason": "multipart_payload_invalid"},
        )
    decoded: list[UserContent | WorkspaceFileInput] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_prompt_draft_decode", "reason": "multipart_item_not_object"},
            )
        item_kind = item.get("kind")
        if item_kind == "workspace-file":
            if set(item) != {"kind", "path", "media_type", "identifier"}:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "workspace_file_fields_invalid"},
                )
            path = item.get("path")
            media_type = item.get("media_type")
            identifier = item.get("identifier")
            if not isinstance(path, str):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "workspace_file_path_not_text"},
                )
            if media_type is not None and not isinstance(media_type, str):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "workspace_file_media_type_not_text"},
                )
            if identifier is not None and not isinstance(identifier, str):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "workspace_file_identifier_not_text"},
                )
            decoded.append(WorkspaceFileInput(path, media_type, identifier))
            continue
        if item_kind == "text":
            if set(item) != {"kind", "text"} or not isinstance(item.get("text"), str):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "multipart_text_invalid"},
                )
            decoded.append(cast(str, item["text"]))
            continue
        if item_kind == "native":
            if (
                set(item) != {"kind", "codec", "value"}
                or item.get("codec") != _USER_CONTENT_CODEC
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "native_item_envelope_or_codec_invalid"},
                )
            native = item.get("value")
            if not isinstance(native, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "native_item_value_not_object"},
                )
            content = decode_user_content_payload(
                cast(Mapping[str, JsonValue], native)
            )
            if len(content) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_prompt_draft_decode", "reason": "native_item_cardinality_invalid"},
                )
            decoded.append(content[0])
            continue
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    result = validate_user_input(tuple(decoded))
    if value["intent"] != _draft_prompt(result):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_prompt_draft_decode", "reason": "multipart_intent_mismatch"},
        )
    return result


class InputFileSource(Protocol):
    async def canonicalize_path(self, path: str) -> str: ...

    async def read_bytes(
        self,
        path: str,
        *,
        max_bytes: "int | None" = None,
    ) -> bytes: ...

    async def close(self) -> None: ...


class ExecutionInputMaterializer:
    """Own input materialization and optional file-source reads."""

    def __init__(
        self,
        access: "InputFileSource | None",
        limits: PromptLimits,
        *,
        object_store: ObjectStore | None = None,
        object_key_factory: "ObjectKeyFactory | None" = None,
        object_domain: PersistenceDomain = PersistenceDomain.EXECUTION,
    ) -> None:
        if not isinstance(limits, PromptLimits):
            raise TypeError("limits must be PromptLimits")
        self._access = access
        self._limits = limits
        self._object_store = object_store
        self._object_key_factory = object_key_factory
        self._object_domain = object_domain
        self._mime = mimetypes.MimeTypes(filenames=())

    async def close(self) -> None:
        if self._access is not None:
            await self._access.close()

    @property
    def access(self) -> "InputFileSource | None":
        return self._access

    @property
    def limits(self) -> PromptLimits:
        return self._limits

    async def canonicalize_files(self, files: Sequence[str]) -> tuple[str, ...]:
        raw_files = normalize_input_files(files)
        if raw_files and self._access is None:
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "files", "reason": "workspace_required"},
            )
        result: list[str] = []
        for path in raw_files:
            try:
                access = self._access
                if access is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                        "phase": "model_input", "reason": "workspace_access_missing",
                    })
                canonical = normalize_workspace_input_path(
                    await access.canonicalize_path(path)
                )
            except AIError as error:
                mapped = _file_request_error(error, request_invalid_reason="path_invalid")
                if mapped is None:
                    raise
                raise mapped from error
            except (TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.REQUEST_FIELD_INVALID,
                    safe_details={"field": "files", "reason": "path_invalid"},
                ) from error
            result.append(canonical)
        return tuple(result)

    async def canonicalize_input(
        self,
        value: _UserPromptInput,
    ) -> CanonicalUserInput:
        canonical = validate_user_input(value)
        if isinstance(canonical, str):
            return canonical
        if not any(isinstance(item, WorkspaceFileInput) for item in canonical):
            return canonical
        if self._access is None:
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "user_prompt", "reason": "workspace_required"},
            )
        values: list[UserContent | WorkspaceFileInput] = []
        for item in canonical:
            if not isinstance(item, WorkspaceFileInput):
                values.append(item)
                continue
            try:
                # Keep request intent independent of the file's current
                # existence; the actual read below is the authorization and
                # admission materialization boundary.
                path = normalize_workspace_input_path(item.path)
            except (AIError, TypeError, ValueError) as error:
                mapped = _file_request_error(
                    error
                    if isinstance(error, AIError)
                    else AIError(ErrorCode.REQUEST_FIELD_INVALID),
                    request_invalid_reason="path_invalid",
                    field="user_prompt",
                )
                if mapped is None:
                    raise
                raise mapped from error
            values.append(
                WorkspaceFileInput(
                    path,
                    mime_type=item.mime_type,
                    identifier=item.identifier,
                )
            )
        return tuple(values)

    def intent(
        self,
        value: _UserPromptInput,
        canonical_files: Sequence[str],
    ) -> InputIntent:
        files = _require_canonical_files(canonical_files)
        return input_intent(value, files)

    async def materialize(
        self,
        value: _UserPromptInput,
        canonical_files: Sequence[str],
    ) -> CanonicalUserInput:
        canonical = validate_user_input(value)
        files = _require_canonical_files(canonical_files)
        workspace_inputs = (
            ()
            if isinstance(canonical, str)
            else tuple(
                item
                for item in canonical
                if isinstance(item, WorkspaceFileInput)
            )
        )
        direct_binary = _binary_parts(canonical)
        if len(direct_binary) + len(workspace_inputs) > self._limits.max_binary_input_parts:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        total_bytes = sum(item.ref.size if isinstance(item, ReferencedContent)
                          else len(item.data) for item in direct_binary)
        if total_bytes > self._limits.max_binary_input_bytes:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if (
            len(direct_binary) + len(workspace_inputs) + len(files)
            > self._limits.max_binary_input_parts
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not files and not workspace_inputs and (
            not direct_binary or isinstance(canonical, MaterializedUserContent)
        ):
            return canonical
        access = self._access
        if (files or workspace_inputs) and access is None:
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={"field": "files", "reason": "workspace_required"},
            )

        additions: list[UserContent] = []
        file_views: list[dict[str, JsonValue]] = []
        materialized_items: list[UserContent] = []
        if isinstance(canonical, str):
            materialized_items.append(canonical)
        else:
            for item in canonical:
                if not isinstance(item, WorkspaceFileInput):
                    if (
                        isinstance(item, BinaryContent)
                        and not isinstance(canonical, MaterializedUserContent)
                        and (
                            not materialized_items
                            or not is_binary_attachment_text(materialized_items[-1], item)
                        )
                    ):
                        materialized_items.append(binary_attachment_text(item))
                    materialized_items.append(item)
                    continue
                remaining = self._limits.max_binary_input_bytes - total_bytes
                if remaining < 0:
                    raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
                addition, view = await self._materialize_workspace_file(
                    item,
                    max_bytes=remaining,
                )
                total_bytes += int(view["size"])
                if total_bytes > self._limits.max_binary_input_bytes:
                    raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
                materialized_items.extend(addition)
                file_views.append(view)
        for path in files:
            media_type = self._media_type(path)
            remaining = self._limits.max_binary_input_bytes - total_bytes
            if remaining < 0:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            try:
                if access is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                        "phase": "model_input", "reason": "workspace_access_missing",
                    })
                body = await access.read_bytes(path, max_bytes=remaining)
            except AIError as error:
                mapped = _file_request_error(error, request_invalid_reason="file_invalid")
                if mapped is None:
                    raise
                raise mapped from error
            total_bytes += len(body)
            if total_bytes > self._limits.max_binary_input_bytes:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            file_views.append(
                {
                    "path": path,
                    "media_type": media_type,
                    "size": len(body),
                    "digest": hashlib.sha256(body).hexdigest(),
                }
            )
            content = BinaryContent(data=body, media_type=media_type)
            file_addition = (binary_attachment_text(content, path=path), content)
            additions.extend(file_addition)
        materialized: CanonicalUserInput = (*additions, *materialized_items)
        validate_user_content(materialized)
        _logger.info(
            "execution input materialized: files=%s binary_bytes=%s",
            len(files) + len(workspace_inputs),
            total_bytes,
        )
        return cast(
            CanonicalUserInput,
            MaterializedUserContent(
                cast(Sequence[UserContent], materialized),
                _input_view(canonical, file_views),
            ),
        )

    async def _materialize_workspace_file(
        self,
        item: WorkspaceFileInput,
        *,
        max_bytes: int,
    ) -> tuple[tuple[UserContent, ...], dict[str, JsonValue]]:
        access = self._access
        if access is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "model_input", "reason": "workspace_access_missing",
            })
        media_type = item.mime_type or self._media_type(
            item.path,
            field="user_prompt",
        )
        try:
            body = await access.read_bytes(
                item.path,
                max_bytes=max_bytes,
            )
        except AIError as error:
            mapped = _file_request_error(
                error,
                request_invalid_reason="file_invalid",
                field="user_prompt",
            )
            if mapped is None:
                raise
            raise mapped from error
        view: dict[str, JsonValue] = {
            "path": item.path,
            "media_type": media_type,
            "size": len(body),
            "digest": hashlib.sha256(body).hexdigest(),
            "identifier": item.identifier,
            "input_identifier": item.identifier,
            "_prompt_occurrence": True,
        }
        content = BinaryContent(
            data=body,
            media_type=media_type,
            identifier=item.identifier,
        )
        return (binary_attachment_text(content, path=item.path), content), view

    def view(self, value: CanonicalUserInput) -> dict[str, JsonValue]:
        """Describe accepted input for a tool without encoding its binary bodies."""
        return dict(value.view) if isinstance(value, MaterializedUserContent) else _input_view(value)

    def capture(self, value: CanonicalUserInput) -> "StoredUserInput":
        """Freeze accepted input bytes without publishing an ObjectStore object."""
        from ..execution import StoredUserInput

        canonical = validate_user_input(value)
        if isinstance(canonical, str):
            return capture_plain_text_input(canonical)
        if not isinstance(value, MaterializedUserContent) and all(isinstance(item, str) for item in canonical):
            return capture_plain_text_input(canonical)
        view = self.view(value)
        return StoredUserInput(
            _USER_CONTENT_CODEC, StoredPayload.inline_json(encode_user_content(canonical)), view,
        )

    async def store(
        self, value: CanonicalUserInput, *, tenant_id: str,
    ) -> "StoredUserInput":
        return await self.materialize_payload(self.capture(value), tenant_id=tenant_id)

    async def materialize_payload(
        self, value: "StoredUserInput", *, tenant_id: str, externalize_text: bool = False,
    ) -> "StoredUserInput":
        """Apply source payload placement to an already frozen accepted input."""
        from ..execution import StoredUserInput

        if not isinstance(value, StoredUserInput):
            raise TypeError("value must be StoredUserInput")
        payload = value.payload
        text = externalize_text and value.codec == _TEXT_CODEC and payload.encoding == "utf-8"
        if payload.kind != "inline" or (not text and (
                value.codec != _USER_CONTENT_CODEC or payload.encoding != "json")):
            return value
        if self._object_store is None:
            if text:
                raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, "Large text input requires object storage")
            return value
        from ..persistence.objects import ObjectKeyFactory, put_runtime_object

        async def write(data: bytes) -> ObjectRef:
            if not isinstance(self._object_key_factory, ObjectKeyFactory):
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "model_input", "reason": "object_key_factory_missing",
                })
            return await put_runtime_object(
                self._object_store, self._object_key_factory, self._object_domain, tenant_id, data,
            )

        if text:
            return replace(value, payload=StoredPayload.object(await write(payload.decode().encode("utf-8"))))

        placed = await store_attachment_payload(
            canonical_json_bytes(payload.value), format="user-content", write_object=write,
        )
        return value if placed is None else replace(value, payload=placed)

    async def restore_session_input(
        self, prompt: str, stored: "StoredUserInput | None", *,
        read_scalar: Callable[["StoredUserInput"], Awaitable[str]],
    ) -> str | Sequence[UserContent]:
        """Restore a canonical turn prompt without reopening its workspace source."""
        if stored is None:
            return prompt
        if stored.codec == "text":
            if prompt:
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "Turn input has two text owners")
            return await read_scalar(stored)
        detached = await self.restore(stored)
        if isinstance(detached, str):
            raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "Detached turn input is not multipart")
        return (*detached, prompt) if prompt else tuple(detached)

    async def restore(self, value: "StoredUserInput") -> CanonicalUserInput:
        from ..execution import StoredUserInput

        if not isinstance(value, StoredUserInput):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "unexpected_input_type"},
            )
        payload = value.payload
        if payload.encoding == "json-attachments":
            if self._object_store is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "model_input", "reason": "attachment_object_store_missing",
                })
            from ..persistence.objects import read_runtime_object

            decoded = await read_attachment_value(
                payload, read_object=lambda ref: read_runtime_object(self._object_store, ref),
            )
        elif payload.kind == "object":
            if self._object_store is None or payload.ref is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "model_input", "reason": "object_store_or_payload_reference_missing",
                })
            from ..persistence.objects import read_runtime_object

            raw = await read_runtime_object(self._object_store, payload.ref)
            try:
                decoded = raw.decode("utf-8") if value.codec == _TEXT_CODEC else json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "stored_user_input", "reason": "input_bytes_not_decodable"},
                ) from error
        else:
            decoded = payload.decode()
        if value.codec == _TEXT_CODEC:
            if not isinstance(decoded, str):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "stored_user_input", "reason": "text_payload_not_text"},
                )
            validate_user_input(decoded)
            return decoded
        if value.codec != _USER_CONTENT_CODEC or not isinstance(decoded, Mapping):
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        content = _decode_user_content(cast(dict[str, JsonValue], decoded))
        return (
            MaterializedUserContent(content, value.view)
            if value.view is not None else content
        )

    def _media_type(self, path: str, *, field: str = "files") -> str:
        media_type, _ = self._mime.guess_type(path, strict=False)
        if not media_type:
            raise AIError(
                ErrorCode.REQUEST_FIELD_INVALID,
                safe_details={
                    "field": field,
                    "reason": "media_type_unknown",
                },
            )
        return media_type


def _file_request_error(
    error: AIError,
    *,
    request_invalid_reason: str,
    field: str = "files",
) -> AIError | None:
    if error.code is ErrorCode.REQUEST_FIELD_INVALID:
        return AIError(
            ErrorCode.REQUEST_FIELD_INVALID,
            retryable=False,
            safe_details={
                "field": field,
                "reason": request_invalid_reason,
            },
        )
    if error.code is ErrorCode.STORAGE_NOT_FOUND:
        return AIError(
            ErrorCode.REQUEST_FIELD_INVALID,
            retryable=False,
            safe_details={"field": field, "reason": "file_not_found"},
        )
    if error.code is ErrorCode.AUTHORIZATION_DENIED:
        return AIError(
            ErrorCode.REQUEST_FIELD_INVALID,
            retryable=False,
            safe_details={"field": field, "reason": "path_not_allowed"},
        )
    return None


def _require_canonical_files(value: Sequence[str]) -> tuple[str, ...]:
    files = normalize_input_files(value)
    for path in files:
        try:
            canonical = normalize_workspace_input_path(path)
        except (TypeError, ValueError) as error:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
        if canonical != path:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    return files


def _binary_parts(
    content: Sequence[UserContent | WorkspaceFileInput],
) -> tuple[BinaryContent | ReferencedContent, ...]:
    return tuple(item for item in content if isinstance(item, (BinaryContent, ReferencedContent)))


def _draft_prompt(value: _UserPromptInput) -> DraftPrompt:
    canonical = validate_user_input(value)
    if isinstance(canonical, str):
        return {"kind": "text", "text": canonical}
    result: list[JsonValue] = []
    for item in canonical:
        if isinstance(item, str):
            result.append({"kind": "text", "text": item})
        elif isinstance(item, WorkspaceFileInput):
            result.append(
                {
                    "kind": "workspace-file",
                    "path": item.path,
                    "media_type": item.mime_type,
                    "identifier": item.identifier,
                }
            )
        elif isinstance(item, BinaryContent):
            result.append(
                {
                    "kind": "binary",
                    "digest": hashlib.sha256(item.data).hexdigest(),
                    "size": len(item.data),
                    "media_type": item.media_type,
                    "identifier": item.identifier,
                    "vendor_metadata": _json_object_or_none(item.vendor_metadata),
                }
            )
        else:
            result.append(
                {
                    "kind": "native",
                    "codec": _USER_CONTENT_CODEC,
                    "value": {"items": [encode_user_content_item(item)]},
                }
            )
    return result


def _input_view(
    value: _UserPromptInput,
    files: Sequence[Mapping[str, JsonValue]] = (),
) -> dict[str, JsonValue]:
    canonical = validate_user_input(value)
    prompt = _draft_prompt(canonical)
    if not isinstance(canonical, str):
        prompt = {"kind": "items", "items": prompt}
    attachments = list(input_attachment_views(canonical, files))
    independent_files = sum(item.get("_prompt_occurrence") is not True for item in files)
    if independent_files:
        # Keep occurrence identities while exposing accepted model-input order.
        attachments = [*attachments[-independent_files:], *attachments[:-independent_files]]
    try:
        normalized = normalize_json_value(
            {
                "version": 1,
                "prompt": prompt,
                "files": [
                    {
                        key: value
                        for key, value in item.items()
                        if key != "_prompt_occurrence"
                    }
                    for item in files
                ],
                "attachments": attachments,
            }
        )
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "input_view_not_json"},
        ) from error
    if not isinstance(normalized, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "input_view_not_object"},
        )
    return normalized


def captured_input_prompt(original: CanonicalUserInput, accepted: CanonicalUserInput) -> CanonicalUserInput:
    """Freeze original inline files from their accepted materialization provenance.

    A projection can discard or transform an original file reference. Leave an
    unmatched reference unresolved so callers can reject only its reprojection.
    """
    if isinstance(original, str) or not any(isinstance(item, WorkspaceFileInput) for item in original):
        return original
    if not isinstance(accepted, MaterializedUserContent):
        return original
    prompt = accepted.view.get("prompt")
    if not isinstance(prompt, Mapping) or prompt.get("kind") != "items":
        return original
    items = prompt.get("items")
    views = accepted.view.get("files")
    if not isinstance(items, list) or not isinstance(views, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "captured_prompt_items_or_files_not_array"},
        )
    occurrences: dict[tuple[str, str | None, str | None], list[tuple[UserContent, ...]]] = {}
    independent_files = len(views) - sum(
        isinstance(item, Mapping) and item.get("kind") == "workspace-file"
        for item in items
    )
    if independent_files < 0:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "captured_prompt_references_exceed_file_count"},
        )
    file_parts = captured_input_files(accepted, independent_files) if independent_files else ()
    position = len(file_parts)
    file_index = 0
    for item in items:
        if not isinstance(item, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "captured_prompt_item_not_object"},
            )
        if item.get("kind") != "workspace-file":
            if (
                item.get("kind") == "binary"
                and position + 1 < len(accepted)
                and isinstance(accepted[position + 1], BinaryContent)
                and is_binary_attachment_text(accepted[position], accepted[position + 1])
            ):
                position += 1
            position += 1
            continue
        if file_index >= len(views):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "captured_file_reference_missing"},
            )
        view = views[file_index]
        parts = tuple(accepted[position:position + 2])
        _validate_captured_file(parts, view)
        if item.get("path") != view.get("path") or item.get("identifier") != view.get("identifier"):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "captured_file_identity_mismatch"},
            )
        key = (item["path"], item.get("media_type"), item.get("identifier"))
        occurrences.setdefault(key, []).append(parts)
        position += 2
        file_index += 1
    result: list[UserContent | WorkspaceFileInput] = []
    for item in original:
        if isinstance(item, WorkspaceFileInput):
            key = (normalize_workspace_input_path(item.path), item.mime_type, item.identifier)
            matches = occurrences.get(key)
            if matches:
                result.extend(matches.pop(0))
                continue
        result.append(item)
    return tuple(result)


def _validate_captured_file(parts: tuple[UserContent, ...], view: JsonValue) -> None:
    if not isinstance(view, Mapping) or len(parts) != 2:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "captured_file_view_or_parts_invalid"},
        )
    label, content = parts
    path = view.get("path")
    if (not isinstance(content, BinaryContent)
        or not isinstance(path, str)
        or not is_binary_attachment_text(label, content, path=path)
        or content.media_type != view.get("media_type") or len(content.data) != view.get("size")
        or hashlib.sha256(content.data).hexdigest() != view.get("digest")):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "captured_file_content_or_metadata_mismatch"},
        )


def captured_input_files(value: CanonicalUserInput, count: int) -> tuple[UserContent, ...]:
    """Read accepted independent files from their captured prefix."""
    if not isinstance(value, MaterializedUserContent):
        raise AIError(ErrorCode.INPUT_CAPTURE_UNAVAILABLE, safe_details={"reason": "accepted_file_view_not_retained"})
    views = value.view.get("files")
    if not isinstance(views, list) or len(views) < count or len(value) < 2 * count:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "captured_file_parts_incomplete"},
        )
    if count == 0:
        return ()
    files = tuple(value[:2 * count])
    for index, view in enumerate(views[-count:]):
        _validate_captured_file(files[2 * index:2 * index + 2], view)
    return files


def merge_captured_input_files(
    prompt: CanonicalUserInput,
    files: Sequence[UserContent],
) -> CanonicalUserInput:
    """Replay captured independent files before the prompt."""
    items = (prompt,) if isinstance(prompt, str) else prompt
    return (*files, *items)


def stored_input_attachment_views(
    value: "StoredUserInput",
) -> tuple[Mapping[str, JsonValue], ...]:
    from ..execution import StoredUserInput

    if not isinstance(value, StoredUserInput):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "unexpected_attachment_input_type"},
        )
    view = value.view
    if view is None:
        return ()
    raw = view.get("attachments")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "attachment_views_not_array"},
        )
    result: list[Mapping[str, JsonValue]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "attachment_view_not_object"},
            )
        result.append(dict(item))
    return tuple(result)


def stored_user_input_view(value: "StoredUserInput") -> dict[str, JsonValue]:
    from ..execution import StoredUserInput

    if not isinstance(value, StoredUserInput):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "unexpected_input_view_type"},
        )
    if value.view is not None:
        return dict(value.view)
    if value.payload.kind != "inline" or value.payload.encoding == "json-attachments":
        raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
    decoded = value.payload.decode()
    if value.codec == _TEXT_CODEC:
        if not isinstance(decoded, str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "stored_user_input", "reason": "input_view_text_not_text"},
            )
        return _input_view(decoded)
    if value.codec != _USER_CONTENT_CODEC or not isinstance(decoded, Mapping):
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    content = _decode_user_content(cast(dict[str, JsonValue], decoded))
    return _input_view(content)


def _json_object_or_none(value: object) -> JsonValue:
    if value is None:
        return None
    try:
        normalized = normalize_json_value(value)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
    if not isinstance(normalized, dict):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    return normalized


def encode_user_content(content: Sequence[UserContent]) -> dict[str, JsonValue]:
    return {"items": [encode_user_content_item(item) for item in content]}


def _encode_task_prompt_item(item: UserContent | WorkspaceFileInput) -> JsonValue:
    if isinstance(item, str):
        return {"kind": "text", "text": item}
    if isinstance(item, WorkspaceFileInput):
        return {
            "kind": "workspace-file",
            "path": item.path,
            "media_type": item.mime_type,
            "identifier": item.identifier,
        }
    return {
        "kind": "native",
        "codec": _USER_CONTENT_CODEC,
        "value": encode_user_content((item,)),
    }


def _decode_user_content(payload: dict[str, JsonValue]) -> tuple[UserContent, ...]:
    if set(payload) != {"items"} or not isinstance(payload.get("items"), list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "user_content_envelope_invalid"},
        )
    try:
        content = tuple(
            decode_user_content_item(item)
            for item in cast(list[object], payload["items"])
        )
    except AIError:
        raise
    except UnsupportedUserContentKind as error:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED) from error
    except (TypeError, ValueError, KeyError, binascii.Error) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "stored_user_input", "reason": "user_content_item_decode_failed"},
        ) from error
    validate_user_content(content)
    return content



__all__ = ["InputFileSource", "encode_user_content",
    "captured_input_files",
    "captured_input_prompt",
    "CanonicalUserInput",
    "ExecutionInputMaterializer",
    "InputIntent",
    "decode_task_prompt_draft",
    "decode_user_content_payload",
    "stored_input_attachment_views",
    "input_intent",
    "merge_captured_input_files",
    "stored_user_input_view",
    "task_prompt_draft",
    "validate_user_input",
]
