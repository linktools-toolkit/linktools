#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "argparse": (".argparse", None),
    "BaseCommand": "._command",
    "BaseCommandGroup": "._command",
    "CommandError": "._command",
    "SubCommand": "._command",
    "SubCommandGroup": "._command",
    "SubCommandWrapper": "._command",
    "subcommand": "._command",
    "subcommand_argument": "._command",
    "SubCommandError": "._command",
    "NotFoundSubCommand": "._command",
    "iter_module_commands": "._command",
    "iter_entry_point_commands": "._command",
    "CommandMain": "._command",
    "CommandParser": "._command",
    "CommandGroupRef": "._command",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
