#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validated inline/object payload descriptors for versioned records."""

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import cast

from ..core import JsonValue, canonical_json_bytes, normalize_json_value
from ._object import ObjectRef

_MAX_INLINE_LIMIT = 256 * 1024
_DIGEST_SIZE = 64


@dataclass(frozen=True, slots=True)
class PayloadPolicy:
    inline_limit_bytes: int = 64 * 1024

    def __post_init__(self) -> None:
        if (
            not isinstance(self.inline_limit_bytes, int)
            or isinstance(self.inline_limit_bytes, bool)
            or not 0 <= self.inline_limit_bytes <= _MAX_INLINE_LIMIT
        ):
            raise ValueError("inline payload limit must be between 0 and 256 KiB")


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class StoredPayload:
    """Own immutable payload data and expose detached JSON consumer views."""

    kind: str
    encoding: str | None
    digest: str
    size: int
    ref: "ObjectRef | None"
    _value: bytes | str | None = field(init=False, repr=False)

    def __init__(
        self,
        kind: str,
        encoding: str | None,
        digest: str,
        size: int,
        value: JsonValue = None,
        ref: "ObjectRef | None" = None,
    ) -> None:
        if kind not in {"inline", "object"}:
            raise ValueError("payload kind is invalid")
        if not isinstance(digest, str) or len(digest) != _DIGEST_SIZE or digest.lower() != digest:
            raise ValueError("payload digest is invalid")
        try:
            int(digest, 16)
        except ValueError as error:
            raise ValueError("payload digest is invalid") from error
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError("payload size is invalid")
        owned_value: bytes | str | None = None
        if kind == "inline":
            if encoding not in {"json", "utf-8", "base64", "json-attachments"} or ref is not None:
                raise ValueError("inline payload descriptor is invalid")
            if encoding == "json-attachments":
                _attachment_refs(value)
                owned_value = canonical_json_bytes(normalize_json_value(value))
                actual_digest, actual_size = digest, size
            elif encoding == "json":
                owned_value = canonical_json_bytes(normalize_json_value(value))
                actual_digest = hashlib.sha256(owned_value).hexdigest()
                actual_size = len(owned_value)
            else:
                actual_digest, actual_size = _inline_digest_size(encoding, value)
                owned_value = cast(str, value)
            if actual_digest != digest or actual_size != size:
                raise ValueError("inline payload digest or size does not match value")
        elif encoding is not None or value is not None or ref is None:
            raise ValueError("object payload descriptor is invalid")
        else:
            if not isinstance(ref, ObjectRef):
                raise TypeError("object payload reference is invalid")
            if ref.digest != digest or ref.size != size:
                raise ValueError("object payload descriptor does not match reference")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "digest", digest)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "ref", ref)
        object.__setattr__(self, "_value", owned_value)

    @property
    def value(self) -> JsonValue:
        if isinstance(self._value, bytes):
            return cast(JsonValue, json.loads(self._value))
        return self._value

    def inline_json_text(self) -> str:
        """Return the exact bytes represented by an inline JSON payload as UTF-8 text."""
        if self.encoding != "json" or not isinstance(self._value, bytes):
            raise ValueError("payload is not inline JSON")
        return self._value.decode("utf-8")

    @classmethod
    def _inline(cls, encoding: str, value: JsonValue) -> "StoredPayload":
        if encoding == "json":
            owned = canonical_json_bytes(normalize_json_value(value))
            digest, size = hashlib.sha256(owned).hexdigest(), len(owned)
        else:
            digest, size = _inline_digest_size(encoding, value)
            owned = cast(str, value)
        if cls is not StoredPayload:
            return cls("inline", encoding, digest, size,
                       cast(JsonValue, json.loads(owned)) if encoding == "json" else value)
        return cls._from_inline(encoding, owned, digest, size)

    @classmethod
    def _from_inline(cls, encoding: str, owned: bytes | str, digest: str, size: int) -> "StoredPayload":
        result = object.__new__(cls)
        object.__setattr__(result, "kind", "inline")
        object.__setattr__(result, "encoding", encoding)
        object.__setattr__(result, "digest", digest)
        object.__setattr__(result, "size", size)
        object.__setattr__(result, "ref", None)
        object.__setattr__(result, "_value", owned)
        return result

    @classmethod
    def inline_json(cls, value: JsonValue) -> "StoredPayload":
        return cls._inline("json", value)

    @classmethod
    def inline_text(cls, value: str) -> "StoredPayload":
        return cls._inline("utf-8", value)

    @classmethod
    def inline_bytes(cls, value: bytes) -> "StoredPayload":
        encoded = base64.b64encode(value).decode("ascii")
        if cls is not StoredPayload or not isinstance(value, bytes):
            return cls._inline("base64", encoded)
        return cls._from_inline("base64", encoded, hashlib.sha256(value).hexdigest(), len(value))

    @classmethod
    def object(cls, reference: "ObjectRef") -> "StoredPayload":
        if not isinstance(reference, ObjectRef):
            raise TypeError("object payload reference is invalid")
        return cls("object", None, reference.digest, reference.size, ref=reference)

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {
            "kind": self.kind,
            "encoding": self.encoding,
            "digest": self.digest,
            "size": self.size,
        }
        if self.kind == "inline":
            value["value"] = self.value
        else:
            assert self.ref is not None
            value["ref"] = {
                "store_id": self.ref.store_id,
                "key": self.ref.key,
            }
        return value

    @classmethod
    def from_json(cls, raw: object) -> "StoredPayload":
        if not isinstance(raw, dict):
            raise ValueError("stored payload must be an object")  # noqa: TRY004
        kind = raw.get("kind")
        encoding = raw.get("encoding")
        digest = raw.get("digest")
        size = raw.get("size")
        if (
            not isinstance(kind, str)
            or not isinstance(digest, str)
            or not isinstance(size, int)
            or isinstance(size, bool)
        ):
            raise ValueError("stored payload fields are invalid")  # noqa: TRY004
        if kind == "inline":
            if "ref" in raw or "value" not in raw:
                raise ValueError("inline payload fields are invalid")
            return cls(kind, encoding if isinstance(encoding, str) else None, digest, size, raw["value"])
        if kind == "object":
            descriptor = raw.get("ref")
            if (
                not isinstance(descriptor, dict)
                or "value" in raw
                or encoding is not None
                or not isinstance(descriptor.get("store_id"), str)
                or not isinstance(descriptor.get("key"), str)
            ):
                raise ValueError("object payload fields are invalid")
            reference = ObjectRef(
                descriptor["store_id"],
                descriptor["key"],
                digest,
                size,
            )
            return cls(kind, None, digest, size, ref=reference)
        raise ValueError("stored payload kind is invalid")

    def object_refs(self) -> tuple["ObjectRef", ...]:
        """Enumerate physical bytes without inspecting opaque application JSON."""
        if self.ref is not None:
            return (self.ref,)
        return _attachment_refs(self.value) if self.encoding == "json-attachments" else ()

    def map_object_refs(self, mapper: Callable[["ObjectRef"], "ObjectRef"]) -> "StoredPayload":
        """Relocate physical references while preserving complete source integrity."""
        if self.ref is not None:
            return StoredPayload.object(mapper(self.ref))
        if self.encoding != "json-attachments":
            return self
        value = self.value
        for attachment, reference in zip(value["attachments"], self.object_refs(), strict=True):
            target = mapper(reference)
            if (target.digest, target.size) != (reference.digest, reference.size):
                raise ValueError("relocated attachment bytes must be unchanged")
            attachment["ref"] = {"store_id": target.store_id, "key": target.key,
                                 "digest": target.digest, "size": target.size}
        return StoredPayload(self.kind, self.encoding, self.digest, self.size, value)

    def decode(self) -> object:
        if self.encoding == "json-attachments":
            raise ValueError("attachment payload requires ObjectStore resolution")
        if self.kind != "inline":
            raise ValueError("object payload requires ObjectStore resolution")
        if self.encoding == "base64":
            return base64.b64decode(str(self.value), validate=True)
        return self.value


def _attachment_refs(value: object) -> tuple[ObjectRef, ...]:
    if (not isinstance(value, dict) or set(value) != {"format", "content", "attachments"}
            or not isinstance(value["format"], str) or not value["format"]
            or not isinstance(value["attachments"], list) or not value["attachments"]):
        raise ValueError("attachment payload manifest is invalid")
    refs, paths = [], set()
    for item in value["attachments"]:
        if not isinstance(item, dict) or set(item) != {"path", "ref"}:
            raise ValueError("attachment payload entry is invalid")
        path, ref = item["path"], item["ref"]
        if (not isinstance(path, list) or not path or any(
                not isinstance(part, str) and (type(part) is not int or part < 0) for part in path)
                or tuple(path) in paths or not isinstance(ref, dict)
                or set(ref) != {"store_id", "key", "digest", "size"}):
            raise ValueError("attachment payload reference is invalid")
        paths.add(tuple(path))
        refs.append(ObjectRef(**ref))
    return tuple(refs)


def payload_fits_inline(payload: StoredPayload, policy: PayloadPolicy) -> bool:
    return len(canonical_json_bytes(payload.to_json())) <= policy.inline_limit_bytes


def _inline_digest_size(encoding: str, value: object) -> tuple[str, int]:
    if encoding == "json":
        normalized = normalize_json_value(value)
        data = canonical_json_bytes(normalized)
    elif encoding == "utf-8":
        if not isinstance(value, str):
            raise ValueError("text payload must be a string")
        data = value.encode("utf-8")
    elif encoding == "base64":
        if not isinstance(value, str):
            raise ValueError("base64 payload must be a string")
        data = value.encode("ascii")
        try:
            decoded = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("base64 payload is invalid") from error
        return hashlib.sha256(decoded).hexdigest(), len(decoded)
    else:
        raise ValueError("payload encoding is invalid")
    return hashlib.sha256(data).hexdigest(), len(data)


__all__ = ["PayloadPolicy", "StoredPayload", "payload_fits_inline"]
