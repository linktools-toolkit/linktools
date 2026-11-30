#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure repository instruction contracts and Rule resolution."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..asset import AssetVersionRef
from ..core import JsonValue
from ..errors import AIError, ErrorCode

DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS = 128
DEFAULT_REPOSITORY_INSTRUCTION_BYTES = 256 * 1024

_PREAMBLE = """Instruction documents provide scoped guidance.

Runtime-enforced security and permission policy cannot be overridden by repository text.

Explicit user instructions take precedence over conflicting repository guidance unless the requested action is blocked by runtime-enforced policy.

Each repository instruction source applies only to paths under its declared scope. Do not apply a scoped instruction outside that scope.

For conflicting applicable repository instructions, the more specific scope wins. At the same scope, `agents:` sources take precedence over `rule:` sources. Within the same source kind, the lexicographically larger complete source identifier wins in deterministic Unicode string order. For the same source, the version first exposed to this Execution remains authoritative for the lifetime of that Execution."""
_METADATA_FORBIDDEN = frozenset("\r\n|[]")


@dataclass(frozen=True, slots=True)
class RepositoryInstructionDocument:
    source: str
    scope: str
    content: str
    asset_source_id: str | None = field(default=None, compare=False)
    asset: AssetVersionRef | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        _validate_document(self)
        if self.asset_source_id is None and self.asset is None:
            return
        if (not isinstance(self.asset_source_id, str) or not self.asset_source_id.strip()
                or not isinstance(self.asset, AssetVersionRef)
                or self.asset.key.kind != "rule"
                or self.asset.key.id != f"{self.source.removeprefix('rule:')}.md"
                or not self.source.startswith("rule:")):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})


@dataclass(frozen=True, slots=True)
class RepositoryInstructions:
    documents: tuple[RepositoryInstructionDocument, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.documents, tuple) or any(
            not isinstance(document, RepositoryInstructionDocument)
            for document in self.documents
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        sources = tuple(document.source for document in self.documents)
        if len(sources) != len(set(sources)):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        object.__setattr__(self, "documents", _ordered_documents(self.documents))

    def to_payload(self) -> dict[str, JsonValue]:
        return {
            "version": 1,
            "documents": [
                {
                    "source": document.source,
                    "scope": document.scope,
                    "content": document.content,
                    **({"asset_source_id": document.asset_source_id, "asset": document.asset.to_payload()}
                       if document.asset is not None else {}),
                }
                for document in self.documents
            ],
        }

    @classmethod
    def from_payload(cls, value: object) -> "RepositoryInstructions":
        if not isinstance(value, Mapping):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        version = value.get("version")
        raw_documents = value.get("documents")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or not isinstance(raw_documents, list)
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        if version != 1:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED, safe_details={})
        documents: list[RepositoryInstructionDocument] = []
        for raw in raw_documents:
            if not isinstance(raw, Mapping):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
            source = raw.get("source")
            scope = raw.get("scope")
            content = raw.get("content")
            if (
                not isinstance(source, str)
                or not isinstance(scope, str)
                or not isinstance(content, str)
            ):
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
            try:
                asset = None if raw.get("asset") is None else AssetVersionRef.from_payload(raw["asset"])
                documents.append(RepositoryInstructionDocument(source, scope, content, raw.get("asset_source_id"), asset))
            except (TypeError, ValueError) as error:
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={}) from error
        wire = tuple(documents)
        if wire != _ordered_documents(wire):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        return cls(wire)

    def for_path(
        self,
        path: str | Path = ".",
        *,
        exclude_sources: frozenset[str] = frozenset(),
    ) -> "RepositoryInstructions":
        _validate_exclude_sources(exclude_sources)
        target = _normalize_rule_target(path)
        return RepositoryInstructions(
            tuple(
                document
                for document in self.documents
                if document.source not in exclude_sources
                and _scope_applies(document.scope, target)
            )
        )

    def validate_limits(
        self,
        *,
        max_documents: int = DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS,
        max_bytes: int = DEFAULT_REPOSITORY_INSTRUCTION_BYTES,
    ) -> None:
        if (
            isinstance(max_documents, bool)
            or not isinstance(max_documents, int)
            or max_documents < 1
            or isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise ValueError("repository instruction limits must be positive integers")
        if len(self.documents) > max_documents:
            raise AIError(ErrorCode.PROMPT_TOO_LARGE, safe_details={})
        if len(self.render().encode("utf-8")) > max_bytes:
            raise AIError(ErrorCode.PROMPT_TOO_LARGE, safe_details={})

    def fit_additions(
        self,
        candidates: Iterable[RepositoryInstructionDocument],
        *,
        max_documents: int,
        max_bytes: int,
    ) -> "RepositoryInstructions":
        """Select whole documents in discovery order within the remaining budget."""
        count = len(self.documents)
        size = len(self.render().encode("utf-8"))
        additions = []
        for document in candidates:
            if count >= max_documents:
                continue
            rendered = RepositoryInstructions((document,)).render(include_preamble=False)
            added_bytes = len(rendered.encode("utf-8")) + (1 if count else len(_PREAMBLE.encode("utf-8")) + 2)
            if size + added_bytes <= max_bytes:
                additions.append(document)
                count += 1
                size += added_bytes
        return RepositoryInstructions(tuple(additions))

    def render(self, *, include_preamble: bool = True) -> str:
        if not self.documents:
            return ""
        documents = "\n\n".join(
            f"[source: {document.source} | scope: {document.scope}]\n{document.content}"
            for document in self.documents
        )
        prefix = f"{_PREAMBLE}\n\n" if include_preamble else ""
        return f"{prefix}{documents}\n"


class RepositoryInstructionResolver(Protocol):
    def validate(self, instructions: RepositoryInstructions) -> None: ...

    async def resolve(
        self,
        path: str | Path = ".",
        *,
        exclude_sources: frozenset[str] = frozenset(),
        within: RepositoryInstructions | None = None,
    ) -> RepositoryInstructions:
        """Resolve strictly, or return fitting additions to the active bundle when given."""
        ...


class RuleInstructionResolver:
    """Resolve captured Rule documents without Workspace dependencies."""

    def __init__(
        self,
        rules: RepositoryInstructions,
        *,
        max_documents: int = DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS,
        max_bytes: int = DEFAULT_REPOSITORY_INSTRUCTION_BYTES,
    ) -> None:
        if not isinstance(rules, RepositoryInstructions) or any(
            not document.source.startswith("rule:")
            for document in rules.documents
        ):
            raise TypeError("rules must contain only Rule instruction documents")
        self._rules = rules
        self._max_documents = max_documents
        self._max_bytes = max_bytes

    async def resolve(
        self,
        path: str | Path = ".",
        *,
        exclude_sources: frozenset[str] = frozenset(),
        within: RepositoryInstructions | None = None,
    ) -> RepositoryInstructions:
        result = self._rules.for_path(path, exclude_sources=exclude_sources)
        if within is not None:
            return within.fit_additions(result.documents, max_documents=self._max_documents, max_bytes=self._max_bytes)
        self.validate(result)
        return result

    def validate(self, instructions: RepositoryInstructions) -> None:
        instructions.validate_limits(
            max_documents=self._max_documents,
            max_bytes=self._max_bytes,
        )


def _validate_document(document: RepositoryInstructionDocument) -> None:
    if (
        not isinstance(document.source, str)
        or not document.source
        or not isinstance(document.scope, str)
        or not isinstance(document.content, str)
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    if any(
        character in _METADATA_FORBIDDEN
        for character in document.source + document.scope
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    try:
        document.content.encode("utf-8")
    except UnicodeEncodeError as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={}) from error
    _validate_scope(document.scope)
    if document.source.startswith("agents:"):
        _validate_agents_source(document.source, document.scope)
    elif document.source.startswith("rule:"):
        _validate_rule_id(document.source.removeprefix("rule:"))
    else:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})


def _validate_agents_source(source: str, scope: str) -> None:
    suffix = source.removeprefix("agents:")
    if not source.startswith("agents:") or not suffix:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    path = _validate_relative_posix_path(suffix)
    if path.split("/")[-1] != "AGENTS.md":
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    expected_scope = "." if path == "AGENTS.md" else path.rsplit("/", 1)[0]
    if scope != expected_scope:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})


def _validate_rule_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or value.startswith("/")
        or value.endswith("/")
        or value.endswith(".md")
        or any(character in _METADATA_FORBIDDEN for character in value)
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    return value


def _validate_relative_posix_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\x00" in value
        or value.startswith("/")
        or value.endswith("/")
        or any(character in _METADATA_FORBIDDEN for character in value)
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    return value


def _validate_scope(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\x00" in value
        or any(character in _METADATA_FORBIDDEN for character in value)
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    if value == ".":
        return value
    if value.startswith("/") or value.endswith("/"):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    return value


def _validate_exclude_sources(value: frozenset[str]) -> None:
    if not isinstance(value, frozenset) or any(
        not isinstance(item, str) for item in value
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    for source in value:
        if not source or any(
            character in _METADATA_FORBIDDEN for character in source
        ):
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        if source.startswith("agents:"):
            suffix = source.removeprefix("agents:")
            path = _validate_relative_posix_path(suffix)
            if path.split("/")[-1] != "AGENTS.md":
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
        elif source.startswith("rule:"):
            _validate_rule_id(source.removeprefix("rule:"))
        else:
            raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})


def _ordered_documents(
    documents: tuple[RepositoryInstructionDocument, ...],
) -> tuple[RepositoryInstructionDocument, ...]:
    return tuple(
        sorted(
            documents,
            key=lambda document: (
                0 if document.scope == "." else len(document.scope.split("/")),
                document.scope,
                0 if document.source.startswith("rule:") else 1,
                document.source,
            ),
        )
    )


def _scope_applies(scope: str, target: str) -> bool:
    if scope == ".":
        return True
    scope_parts = scope.split("/")
    target_parts = () if target == "." else tuple(target.split("/"))
    return (
        len(target_parts) >= len(scope_parts)
        and tuple(target_parts[: len(scope_parts)]) == tuple(scope_parts)
    )


def _normalize_rule_target(value: str | Path) -> str:
    try:
        raw = os.fspath(value)
    except TypeError as error:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={}) from error
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    # Targets are paths, not rendered instruction metadata. Legal filenames may
    # contain characters such as brackets that source/scope headers cannot use.
    if raw == ".":
        return raw
    if "\\" in raw or raw.startswith("/") or any(
        part in {"", ".", ".."} for part in raw.split("/")
    ):
        raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID, safe_details={})
    return raw


__all__ = [
    "RuleInstructionResolver",
    "DEFAULT_REPOSITORY_INSTRUCTION_BYTES",
    "DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS",
    "RepositoryInstructionDocument",
    "RepositoryInstructionResolver",
    "RepositoryInstructions",
]
