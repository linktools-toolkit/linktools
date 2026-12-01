#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author    : HuJi <jihu.hj@alibaba-inc.com>
# Datetime  : 2022/1/13 下午8:38
# User      : huji
# Product   : PyCharm
# Project   : link

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "IPA": "._ipa",
    "IPAError": "._ipa",
    "SibError": "._sib",
    "Sib": "._sib",
    "SibDevice": "._sib",
    "GoIOSError": "._ios",
    "GoIOS": "._ios",
    "GoIOSDevice": "._ios",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
