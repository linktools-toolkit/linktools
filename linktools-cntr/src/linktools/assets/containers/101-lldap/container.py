#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLDAP container definition."""
import os
import re
from typing import TYPE_CHECKING

from linktools import utils
from linktools.cli import CommandError
from linktools.cntr import BaseContainer, ContainerError
from linktools.cntr.ext import Flare, load_port_url
from linktools.core import ConfigRef, ConfigField, LazyProvider
from linktools.decorator import cached_property

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any
    from linktools.cntr import OperationContext, Integrations
    from linktools.types import PathType
    from linktools.core import ConfigResolver


class Container(BaseContainer):
    @cached_property
    def fields(self) -> "dict[str, Any]":
        def get_base_dn(cfg: "ConfigResolver") -> str:
            domain = cfg.get("NGINX_ROOT_DOMAIN")
            parts = domain.split(".") if isinstance(domain, str) else ()
            if (len(parts) < 2 or len(domain) > 253 or parts[-1].isdigit() or
                    not all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part) for part in parts)):
                return "dc=example,dc=org"
            return ",".join(f"dc={part}" for part in parts)

        return dict(
            LLDAP_TAG="stable",
            LLDAP_PORT=ConfigField(cast=int, default=0),
            LLDAP_WEB_PORT=ConfigField(cast=int, default=0),
            LLDAP_BASE_DN=ConfigField(provider=LazyProvider(get_base_dn)),
            LLDAP_ADMIN_PASSWORD=ConfigField(secret=True, provider=LazyProvider(
                self._prompt_admin_password, cached=True,
            )),
        )

    def _prompt_admin_password(self, config) -> str:
        from linktools.rich import prompt
        return prompt("LLDAP_ADMIN_PASSWORD", default=utils.random_string(20), password=True)

    @cached_property
    def integrations(self) -> "Integrations":
        return [
            Flare.container("LDAP", "account", load_port_url(
                ConfigRef("LLDAP_WEB_PORT"),
                https=False,
            )),
        ]

    def on_check(self, context: "OperationContext") -> None:
        if not self.get_config("LLDAP_BASE_DN"):
            raise ContainerError("LLDAP base DN must not be empty")
        if not self.get_config("LLDAP_ADMIN_PASSWORD"):
            raise ContainerError("LLDAP administrator password must not be empty")

    @classmethod
    def _create_secret_file(cls, path: "PathType", length: int = 48) -> None:
        if os.path.exists(path):
            if not os.path.isfile(path):
                raise CommandError(f"Path {path} exists and is not a file.")
            return

        utils.write_file(path, utils.random_string(length))


    def on_starting(self, context: "OperationContext") -> None:
        secret_path = self.get_app_path("secrets")
        secret_path.mkdir(parents=True, exist_ok=True)
        self.get_app_path("data").mkdir(parents=True, exist_ok=True)
        self.runtime.chmod(secret_path, 0o700, recursive=True)
        self._create_secret_file(secret_path / "jwt_secret", length=64)

    @cached_property
    def config_path(self) -> "Path":
        return self.prepare_files({
            "lldap_config.toml": self.render_template(self.get_source_path("templates", "lldap_config.toml")),
            "ldap_user_pass": str(self.get_config("LLDAP_ADMIN_PASSWORD")),
        })
