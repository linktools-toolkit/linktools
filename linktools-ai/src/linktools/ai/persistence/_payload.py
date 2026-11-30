#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded decompression for bytes selected by their fixed content address."""

import zlib

from ..errors import AIError, ErrorCode

PAYLOAD_COMPRESS_MINIMUM = 16 * 1024


def encode_payload_bytes(raw: bytes) -> tuple[str, bytes]:
    content = raw
    codec = "raw"
    if len(raw) >= PAYLOAD_COMPRESS_MINIMUM:
        compressed = zlib.compress(raw)
        if len(compressed) <= len(raw) * 0.9:
            content = compressed
            codec = "zlib"
    return codec, content


def decode_payload_bytes(
    content: bytes, *, codec: str, raw_digest: str, raw_size: int,
) -> bytes:
    if type(raw_size) is not int or raw_size < 0:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "payload", "reason": "raw_size_invalid"},
        )
    if codec == "zlib":
        try:
            decoder = zlib.decompressobj()
            # The extra byte distinguishes a false declared size without ever
            # materializing the rest of an oversized compressed payload.
            content = decoder.decompress(content, raw_size + 1)
            if (len(content) > raw_size or not decoder.eof
                    or decoder.unused_data or decoder.unconsumed_tail):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "payload", "reason": "compressed_stream_boundary_invalid"},
                )
        except (zlib.error, OverflowError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "payload", "reason": "compressed_stream_unreadable"},
            ) from error
    elif codec != "raw":
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "payload", "reason": "codec_unsupported"},
        )
    if len(content) != raw_size:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "payload", "reason": "decoded_size_mismatch"},
        )
    return content


__all__ = ["PAYLOAD_COMPRESS_MINIMUM", "encode_payload_bytes", "decode_payload_bytes"]
