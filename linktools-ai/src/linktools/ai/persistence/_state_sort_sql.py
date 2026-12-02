#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preserve byte ordering when MySQL State stores sort keys as text."""

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy import LargeBinary
    from sqlalchemy.sql.elements import ColumnElement


@lru_cache(maxsize=1)
def state_sort_key_type() -> "LargeBinary":
    from sqlalchemy import LargeBinary
    from sqlalchemy.dialects.mysql import LONGTEXT
    from sqlalchemy.types import TypeDecorator

    class HexSortKey(TypeDecorator):
        impl = LONGTEXT
        cache_ok = True

        def process_bind_param(self, value, dialect):
            return None if value is None else value.hex()

        def process_result_value(self, value, dialect):
            return None if value is None else bytes.fromhex(value)

    return LargeBinary().with_variant(
        HexSortKey(charset="utf8mb4", collation="utf8mb4_bin"), "mysql",
    )


@lru_cache(maxsize=1)
def _sort_key_expression():
    from sqlalchemy import LargeBinary
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.sql.functions import FunctionElement

    class BinarySortKey(FunctionElement[bytes]):
        type = LargeBinary()
        inherit_cache = True

    @compiles(BinarySortKey)
    def compile_binary(element, compiler, **kwargs):
        return compiler.process(next(iter(element.clauses)), **kwargs)

    @compiles(BinarySortKey, "mysql")
    def compile_mysql(element, compiler, **kwargs):
        column = compiler.process(next(iter(element.clauses)), **kwargs)
        # MySQL 5.7 overflows UNHEX's declared result width for utf8mb4 LONGTEXT.
        # The persisted hex alphabet is ASCII; converting it keeps the bytes unchanged.
        return f"UNHEX(CONVERT({column} USING ascii))"

    return BinarySortKey


def binary_sort_key(column: "ColumnElement[bytes]") -> "ColumnElement[bytes]":
    """Normalize the State column before SQL ordering, joins and owner unions."""
    if column.type is state_sort_key_type():
        return _sort_key_expression()(column).label("sort_key")
    return column


__all__ = ["state_sort_key_type", "binary_sort_key"]
