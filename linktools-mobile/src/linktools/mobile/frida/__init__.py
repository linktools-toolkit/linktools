#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@author  : Hu Ji
@file    : frida.py
@time    : 2018/11/25
@site    :
@software: PyCharm

              ,----------------,              ,---------,
         ,-----------------------,          ,"        ,"|
       ,"                      ,"|        ,"        ,"  |
      +-----------------------+  |      ,"        ,"    |
      |  .-----------------.  |  |     +---------+      |
      |  |                 |  |  |     | -==----'|      |
      |  | $ sudo rm -rf / |  |  |     |         |      |
      |  |                 |  |  |/----|`---=    |      |
      |  |                 |  |  |   ,/|==== ooo |      ;
      |  |                 |  |  |  // |(((( [33]|    ,"
      |  `-----------------'  |," .;'| |((((     |  ,"
      +-----------------------+  ;;  | |         |,"
         /_)______________(_/  //'   | +---------+
    ___________________________/___  `,
   /  oooooooooooooooo  .o.  oooo /,   `,"-----------
  / ==ooooooooooooooo==.o.  ooo= //   ,``--{)B     ,"
 /_==__==========__==_ooo__ooo=_/'   /___________,"
"""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "FridaApplication": "._app",
    "FridaReactor": "._app",
    "FridaSession": "._app",
    "FridaScript": "._app",
    "FridaDeviceHandler": "._app",
    "FridaSessionHandler": "._app",
    "FridaScriptHandler": "._app",
    "FridaFileHandler": "._app",
    "FridaUserScript": "._script",
    "FridaScriptFile": "._script",
    "FridaShareScript": "._script",
    "FridaEvalCode": "._script",
    "FridaServer": "._server",
    "FridaAndroidServer": "._server",
    "FridaIOSServer": "._server",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
