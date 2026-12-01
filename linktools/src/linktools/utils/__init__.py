#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "ignore_errors": "._common",
    "cast": "._common",
    "int": ("._common", "cast_int"),
    "bool": ("._common", "cast_bool"),
    "coalesce": "._common",
    "is_contain": "._common",
    "is_empty": "._common",
    "get_item": "._common",
    "pop_item": "._common",
    "get_list_item": "._common",
    "make_uuid": "._common",
    "random_string": "._common",
    "gzip_compress": "._common",
    "parse_version": "._common",
    "get_char_width": "._common",
    "let": "._common",
    "also": "._common",
    "list2cmdline": "._common",
    "cmdline2list": "._common",
    "get_environ": "._common",
    "get_logger": "._common",
    "get_hash": "._hash",
    "get_hash_ident": "._hash",
    "get_file_hash": "._hash",
    "get_md5": "._hash",
    "get_file_md5": "._hash",
    "verify_file": "._hash",
    "is_sub_path": "._files",
    "join_path": "._files",
    "safe_join": "._files",
    "ensure_within": "._files",
    "read_file": "._files",
    "write_file": "._files",
    "atomic_write": "._files",
    "atomic_replace": "._files",
    "remove_file": "._files",
    "clear_directory": "._files",
    "safe_remove": "._files",
    "safe_rmtree": "._files",
    "make_url": "._urls",
    "join_url": "._urls",
    "parse_header": "._urls",
    "parse_cookie": "._urls",
    "guess_file_name": "._urls",
    "user_agent": "._urls",
    "safe_extract": "._archive",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
