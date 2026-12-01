#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""System / platform helpers.

Splits the legacy ``platform.py`` into focused submodules (platform, user,
network, ports, wait, interpreter) and adds the platform/arch
normalisation API. Consumers import from ``linktools.system``.
"""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "get_system": "._platform",
    "get_machine": "._platform",
    "is_unix_like": "._platform",
    "is_windows": "._platform",
    "normalize_platform": "._platform",
    "normalize_arch": "._platform",
    "get_user": "._user",
    "get_uid": "._user",
    "get_gid": "._user",
    "get_shell_path": "._user",
    "get_lan_ip": "._network",
    "get_wan_ip": "._network",
    "bind": "._ports",
    "is_port_free": "._ports",
    "get_free_port": "._ports",
    "reserve_tcp_port": "._ports",
    "wait_event": "._wait",
    "wait_thread": "._wait",
    "wait_process": "._wait",
    "get_interpreter": "._interpreter",
    "get_interpreter_ident": "._interpreter",
    "SUPPORTED_SHELLS": "._shell",
    "ShellScript": "._shell",
    "get_default_shell": "._shell",
    "get_shell": "._shell",
    "CommandStub": "._stub",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
