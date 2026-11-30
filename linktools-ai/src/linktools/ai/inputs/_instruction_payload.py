#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Accepted instruction payloads separate semantic identity from stored bytes."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

from ..core import ImmutableJsonMapping, JsonValue, PersistenceDomain, canonical_json_bytes, canonical_sha256
from ..errors import AIError, ErrorCode
from ..execution import RuntimePayloadRef
from ..spec import RepositoryInstructions
from ..storage import StoredPayload


@dataclass(frozen=True, slots=True)
class RepositoryInstructionPayload:
    semantic_digest: str
    instructions: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        if (not isinstance(self.semantic_digest, str) or len(self.semantic_digest) != 64
                or any(character not in "0123456789abcdef" for character in self.semantic_digest)
                or not isinstance(self.instructions, Mapping)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_payload", "reason": "instruction_digest_or_envelope_invalid"},
            )
        try:
            object.__setattr__(self, "instructions", ImmutableJsonMapping(self.instructions))
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_payload", "reason": "instruction_payload_not_json"},
            ) from error

    @classmethod
    def capture(
        cls, accepted: RepositoryInstructions, stored: Mapping[str, JsonValue],
    ) -> "RepositoryInstructionPayload":
        return cls(canonical_sha256(accepted.to_payload()), stored)

    def has_same_content(self, other: "RepositoryInstructionPayload") -> bool:
        """Compare accepted content across full-body and retained Rule projections."""
        return (self.semantic_digest == other.semantic_digest
                and canonical_json_bytes(self._content_projection())
                == canonical_json_bytes(other._content_projection()))

    def _content_projection(self) -> dict[str, JsonValue]:
        value = dict(self.instructions)
        documents = value.get("documents")
        if not isinstance(documents, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_payload", "reason": "instruction_documents_not_array"},
            )
        projected = []
        for raw in documents:
            if not isinstance(raw, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "repository_instruction_payload", "reason": "instruction_document_not_object"},
                )
            document = dict(raw)
            if ("content" in document and "content_digest" not in document
                    and document.get("asset") is not None and document.get("asset_source_id") is not None):
                content = document.pop("content")
                if not isinstance(content, str):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "repository_instruction_payload", "reason": "instruction_content_not_text"},
                    )
                document["content_digest"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            projected.append(document)
        value["documents"] = projected
        return value

    def to_reference(self, source_domain: PersistenceDomain) -> RuntimePayloadRef:
        kind = self._kind(source_domain)
        return RuntimePayloadRef(StoredPayload.inline_json({
            "kind": kind, "version": 1,
            "semantic_digest": self.semantic_digest, "instructions": dict(self.instructions),
        }), source_domain)

    @classmethod
    def from_reference(
        cls, reference: RuntimePayloadRef, *, source_domain: PersistenceDomain | None = None,
    ) -> "RepositoryInstructionPayload":
        if (not isinstance(reference, RuntimePayloadRef)
                or source_domain is not None and reference.source_domain is not source_domain
                or reference.payload.kind != "inline" or reference.payload.encoding != "json"):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_payload", "reason": "instruction_reference_domain_or_encoding_invalid"},
            )
        kind = cls._kind(reference.source_domain)
        value = reference.payload.decode()
        if (not isinstance(value, Mapping)
                or set(value) != {"kind", "version", "semantic_digest", "instructions"}
                or value["kind"] != kind
                or type(value["version"]) is not int):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_payload", "reason": "instruction_envelope_invalid"},
            )
        if value["version"] != 1:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        return cls(value["semantic_digest"], value["instructions"])

    @classmethod
    def _kind(cls, source_domain: PersistenceDomain) -> str:
        if source_domain is PersistenceDomain.EXECUTION:
            return "repository-instruction-admission"
        if source_domain is PersistenceDomain.CHECKPOINT:
            return "repository-instruction-overlay"
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "repository_instruction_payload", "reason": "instruction_source_domain_unsupported"},
        )


__all__ = ["RepositoryInstructionPayload"]
