#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Optional Git support backed by Dulwich on Python 3.10+."""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "GitRepository": "._repository",
    "GitHead": "._repository",
    "GitSyncPolicy": "._sync",
    "GitProgressStream": "._progress",
    "GitError": "linktools.errors",
    "GitDivergedError": "linktools.errors",
    "GitUnavailableError": "linktools.errors",
    "is_git_available": "._support",
    "get_git_unavailable_reason": "._support",
    "require_git_available": "._support",
}

__all__ = list(_EXPORTS)
_resolve, __dir__ = _lazy_exports(globals(), _EXPORTS)


def __getattr__(name: str) -> object:
    if name in ("GitHead", "GitRepository"):
        from linktools.errors import GitUnavailableError, missing_optional_class
        from ._support import require_git_available

        try:
            require_git_available()
        except GitUnavailableError as error:
            value = missing_optional_class(name, "git", error)
            globals()[name] = value
            return value
    return _resolve(name)
