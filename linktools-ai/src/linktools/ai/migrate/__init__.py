#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Explicit database schema provisioning for deployment tooling."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

from ._metrics import (
    provision_metrics_database,
    provision_metrics_sqlite,
    validate_metrics_database,
    validate_metrics_sqlite,
)

if TYPE_CHECKING:
    from ._database import (
        build_sql_schema_metadata,
        provision_asset_database,
        provision_database,
        provision_runtime_database,
    )

__all__ = [
    "build_sql_schema_metadata",
    "provision_asset_database",
    "provision_database",
    "provision_metrics_database",
    "provision_metrics_sqlite",
    "provision_runtime_database",
    "validate_metrics_database",
    "validate_metrics_sqlite",
]


_EXPORT_MODULES = {
    "build_sql_schema_metadata": "._database",
    "provision_asset_database": "._database",
    "provision_database": "._database",
    "provision_runtime_database": "._database",
}

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
