#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Pure-Python (paramiko) SSH support.

Public API (stable -- linktools-mobile subclasses it)::

    from linktools.ssh import SSHClient, SSHForward, SSHReverse
    from linktools.ssh import SSHHostKeyPolicy

``import linktools.ssh`` does NOT require paramiko/scp: only ``SSHClient`` does
(it needs the optional ``linktools[ssh]`` extra). ``SSHForward`` / ``SSHReverse``
/ ``SSHHostKeyPolicy`` / ``host_key_policy_class`` are paramiko-free at import
time (paramiko is imported lazily when actually used). Without paramiko,
``SSHClient`` becomes a placeholder that raises ``ModuleError`` on use.
"""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "SSHClient": "._client",
    "SSHForward": "._forward",
    "SSHReverse": "._forward",
    "SSHHostKeyPolicy": "._hostkey",
    "host_key_policy_class": "._hostkey",
    "SSHError": "linktools.errors",
    "SSHConnectionError": "linktools.errors",
    "SSHAuthenticationError": "linktools.errors",
    "SSHHostKeyError": "linktools.errors",
    "SSHCommandError": "linktools.errors",
    "SSHChannelError": "linktools.errors",
    "SSHTransferError": "linktools.errors",
    "SSHForwardError": "linktools.errors",
    "SSHTimeoutError": "linktools.errors",
}

__all__ = list(_EXPORTS)
_resolve, __dir__ = _lazy_exports(globals(), _EXPORTS)


def __getattr__(name: str) -> object:
    if name != "SSHClient":
        return _resolve(name)
    try:
        return _resolve(name)
    except ImportError as error:
        # Only the declared optional dependencies may become a placeholder.
        missing = (error.name or "").split(".", 1)[0]
        if missing not in ("paramiko", "scp"):
            raise
        from linktools.errors import missing_optional_class

        value = missing_optional_class(name, "ssh", error)
        globals()[name] = value
        return value
