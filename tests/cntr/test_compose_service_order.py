#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pytest

from linktools.cntr.errors import ContainerError
from linktools.cntr.runtime.compose import order_services


def test_newly_ready_service_retains_selection_priority() -> None:
    services = {
        "early": {"network_mode": "service:root", "depends_on": {
            "root": {}, "optional": {"required": False},
        }},
        "root": {},
        "late": {},
    }

    assert order_services((), ["early", "root", "late", "early"], {"services": services}) == (
        "root", "early", "late",
    )


def test_blocked_services_remain_listed_in_cycle_error() -> None:
    services = {
        "after": {"depends_on": ["a"]},
        "independent": {},
        "b": {"ipc": "service:a"},
        "a": {"depends_on": ["b"]},
    }

    with pytest.raises(ContainerError, match=r"^Compose dependency cycle at a, after, b$"):
        order_services((), services, {"services": services})
