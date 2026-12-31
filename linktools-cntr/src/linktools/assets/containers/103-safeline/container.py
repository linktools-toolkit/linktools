#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SafeLine WAF container definition."""
from secrets import token_hex
from typing import TYPE_CHECKING

from linktools.cli import subcommand
from linktools.cntr import BaseContainer
from linktools.cntr.ext import Flare, Nginx, endpoint, load_port_url
from linktools.core import ConfigRef, ConfigLazy, ConfigField, LazyProvider
from linktools.decorator import cached_property

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any
    from linktools.cntr import OperationContext, Integrations


class Container(BaseContainer):

    @property
    def dependencies(self) -> "Iterable[str]":
        return ["nginx"]

    @cached_property
    def fields(self) -> "dict[str, Any]":
        return dict(
            SAFELINE_TAG="latest",
            SAFELINE_IMAGE_PREFIX="chaitin",
            SAFELINE_DOMAIN=Nginx.domain(self),
            SAFELINE_AUTH_ENABLED=ConfigField(cast=bool, default=True),
            SAFELINE_POSTGRES_PASSWORD=ConfigField(default="Pg-pAssw0rd", secret=True),
            SAFELINE_SUBNET_PREFIX="172.22.222",
            SAFELINE_ORIGIN_SUBNET_PREFIX="172.22.223",
            SAFELINE_ARCH_SUFFIX="",
            SAFELINE_REGION="",
            SAFELINE_PORT=ConfigField(cast=int, default=9200),
            SAFELINE_API_TOKEN=ConfigField(default="", secret=True),
            SAFELINE_DETECTOR_MGMT_TOKEN=ConfigField(
                secret=True, provider=LazyProvider(lambda r: token_hex(32), cached=True),
            ),
            SAFELINE_MGT_INTERNAL_TOKEN=ConfigField(
                secret=True, provider=LazyProvider(lambda r: token_hex(32), cached=True),
            ),
        )

    @cached_property
    def integrations(self) -> "Integrations":
        return endpoint(
            self,
            domain=ConfigRef("SAFELINE_DOMAIN"),
            proxy="https://safeline-mgt:1443",
            auth=Nginx.Auth(
                enabled=ConfigLazy(lambda config: None if config.get("SAFELINE_AUTH_ENABLED") else False),
                bypass=(r"\.(css|js)$",),
                headers={"X-SLCE-API-TOKEN": ConfigRef("SAFELINE_API_TOKEN")},
            ),
            extensions=[
                Flare.links(
                    Flare.public(),
                    Flare.container(
                        url=load_port_url(ConfigRef("SAFELINE_PORT"), https=True),
                    ),
                    name="Safeline",
                    icon="alienOutline",
                    desc="雷池WAF",
                ),
            ],
        )

    @subcommand("reset-admin", help="reset safeline admin password")
    def on_reset_admin(self) -> None:
        self.runtime.create_docker_process(
            "exec", "-it", self.get_service_name("safeline-mgt"),
            "resetadmin"
        ).call()

