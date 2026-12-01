#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model construction, custom binding contracts, and model input types."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from ._contract import ModelBinding, ModelInputValidator

if TYPE_CHECKING:
    from pydantic_ai.messages import AudioMediaType, DocumentMediaType, ImageMediaType, VideoMediaType

    from ._client_request import ModelClientRequest, ModelClientRequestRecorder, ModelClientResponse
    from ._errors import model_binding_error, model_request_error
    from ._stream_attempt import ModelStreamAttempt
    from ._factory import create_model_binding
    from ._fallback import FallbackBinding
    from ._input import model_input_content, validate_model_input, validate_model_inputs
    from ._referenced_content import ReferencedContent, ReferencedInputOrigin
    from ._referenced_input import ReferencedInputModel
    from ._response import project_model_attempts, project_model_response_attempts
    from ._graph_input import capture_native_graph_input, native_graph_input_content, native_graph_input_metadata
    from ._user_input import (
        CanonicalUserInput,
        MaterializedUserContent,
        StoredUserInput,
        UserPromptInput,
        append_user_input_text,
        capture_plain_text_input,
        normalize_input_files,
        plain_text_input_content,
        validate_user_content,
        validate_user_input,
    )

__all__ = [
    "capture_plain_text_input", "plain_text_input_content",
    "capture_native_graph_input", "native_graph_input_content", "native_graph_input_metadata",
    "model_input_content",
    "project_model_attempts", "project_model_response_attempts",
    "ReferencedContent", "ReferencedInputOrigin", "ReferencedInputModel", "ModelInputValidator", "model_request_error",
    "StoredUserInput",
    "CanonicalUserInput",
    "MaterializedUserContent",
    "append_user_input_text",
    "UserPromptInput",
    "validate_user_content",
    "validate_user_input",
    "normalize_input_files",

    "AudioMediaType", "DocumentMediaType", "ImageMediaType", "VideoMediaType",
    "ModelBinding", "FallbackBinding", "create_model_binding", "model_binding_error",
    "ModelClientRequest", "ModelClientRequestRecorder", "ModelClientResponse", "ModelStreamAttempt",
    "validate_model_input", "validate_model_inputs",
]

_EXPORT_MODULES = {
    "AudioMediaType": "pydantic_ai.messages",
    "DocumentMediaType": "pydantic_ai.messages",
    "ImageMediaType": "pydantic_ai.messages",
    "VideoMediaType": "pydantic_ai.messages",
    "ModelClientRequest": "._client_request",
    "ModelClientRequestRecorder": "._client_request",
    "ModelClientResponse": "._client_request",
    "model_binding_error": "._errors",
    "model_request_error": "._errors",
    "ModelStreamAttempt": "._stream_attempt",
    "create_model_binding": "._factory",
    "FallbackBinding": "._fallback",
    "model_input_content": "._input",
    "validate_model_input": "._input",
    "validate_model_inputs": "._input",
    "ReferencedContent": "._referenced_content",
    "ReferencedInputOrigin": "._referenced_content",
    "ReferencedInputModel": "._referenced_input",
    "project_model_attempts": "._response",
    "project_model_response_attempts": "._response",
    "capture_native_graph_input": "._graph_input",
    "native_graph_input_content": "._graph_input",
    "native_graph_input_metadata": "._graph_input",
    "capture_plain_text_input": "._user_input",
    "plain_text_input_content": "._user_input",
    "StoredUserInput": "._user_input",
    "CanonicalUserInput": "._user_input",
    "MaterializedUserContent": "._user_input",
    "append_user_input_text": "._user_input",
    "UserPromptInput": "._user_input",
    "validate_user_content": "._user_input",
    "validate_user_input": "._user_input",
    "normalize_input_files": "._user_input",
}


# Reload retains module globals; refresh the exports from their owners.
for _export in _EXPORT_MODULES:
    globals().pop(_export, None)
del _export


def __getattr__(name: str) -> object:
    """Load the owning implementation only when a public model export is used."""
    if name not in __all__ or (module := _EXPORT_MODULES.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
