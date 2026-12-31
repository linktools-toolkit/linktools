#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Persistent container settings are not subject to cache eviction."""


def test_settings_is_not_backed_by_cache(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    nginx.settings.set("k", "v")
    # Never touches the cache store at all.
    assert nginx.environ.cache.namespace("cntr:app:nginx").get("k") is None


def test_settings_survives_a_cache_sweep(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    nginx.settings.set("mount_paths", {"web": {"/data": "/host/data:/data:rw"}})

    fresh_manager.environ.clean_temp_files(expire_days=0)  # sweep everything cache-side

    assert nginx.settings.get("mount_paths") == {"web": {"/data": "/host/data:/data:rw"}}
