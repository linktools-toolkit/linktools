#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PEP 562 exports for package facades."""

from importlib import import_module
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union


__all__ = ["lazy_exports"]


_Target = Union[str, Tuple[str, Optional[str]]]


def lazy_exports(
    namespace: "Dict[str, Any]", exports: "Mapping[str, _Target]",
) -> "Tuple[Callable[[str], Any], Callable[[], List[str]]]":
    """Resolve only declared names and cache the actual module or attribute."""
    package = namespace["__name__"]
    for name in exports:
        namespace.pop(name, None)

    def get(name: str) -> Any:
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        path, symbol = (target, name) if isinstance(target, str) else target
        module = import_module(path, package)
        value = module if symbol is None else getattr(module, symbol)
        namespace[name] = value
        return value

    def names() -> "List[str]":
        return sorted(set(namespace) | set(exports))

    return get, names
