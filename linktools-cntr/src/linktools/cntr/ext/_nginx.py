#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nginx declarations, lazy domain configuration, and site resolution."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._base import Integration

if TYPE_CHECKING:
    from typing import Any, Mapping, Optional, Sequence
    from linktools.core import ConfigResolver, ConfigValue, LazyProvider
    from linktools.types import PathType
    from ..container import BaseContainer


class Nginx(Integration):
    """One nginx site, referenced by its original declaration object."""

    consumer = "nginx"

    @dataclass(frozen=True)
    class Auth:
        """Site authentication policy; a None enabled value inherits the global switch."""

        enabled: "bool | ConfigValue | None" = None
        bypass: "Sequence[str | ConfigValue] | ConfigValue" = ()
        headers: "Mapping[str, str | ConfigValue] | ConfigValue | None" = None

    @dataclass(frozen=True)
    class Waf:
        """Site WAF policy; a None enabled value inherits the global switch."""

        enabled: "bool | ConfigValue | None" = None
        bypass: "Sequence[str | ConfigValue] | ConfigValue" = ()

    @classmethod
    def site(
            cls,
            server_name: "str | ConfigValue",
            proxy: "str | ConfigValue | None" = None,
            template: "PathType | ConfigValue | None" = None,
            https: "bool | ConfigValue | None" = None,
            waf: "Nginx.Waf | bool | ConfigValue | None" = None,
            auth: "Nginx.Auth | bool | ConfigValue | None" = None,
            public_url: "str | ConfigValue | None" = None,
            cert_domains: "Sequence[str | ConfigValue] | ConfigValue" = (),
            template_vars: "Optional[Mapping[str, Any]]" = None,
            *,
            default_server: "bool | ConfigValue" = False,
    ) -> "Nginx":
        self = cls()
        self.server_name = server_name
        self.default_server = default_server
        self.proxy = proxy
        self.template = template
        self.https = https
        self.waf = waf
        self.auth = auth
        self.public_url = public_url
        self.cert_domains = tuple(cert_domains) if type(cert_domains) in (tuple, list) else cert_domains
        self.template_vars = {} if template_vars is None else template_vars
        return self

    @classmethod
    def domain(cls, container: "BaseContainer", name: "Optional[str]" = None) -> "LazyProvider":
        """Resolve a container's domain from the installed nginx configuration."""
        from linktools.core import LazyProvider

        def get_domain(config: "ConfigResolver") -> str:
            nginx = container.containers["nginx"]
            if not nginx.enable:
                return ""
            root = nginx.validate_root_domain(config.get("NGINX_ROOT_DOMAIN"))
            if (not config.get("NGINX_WILDCARD_DOMAIN_ENABLED", type=bool)
                    or not isinstance(root, str) or root.lower() in ("", "_", "localhost")
                    or root.rsplit(".", 1)[-1].isdigit()):
                return root
            if name is None:
                return f"{container.name}.{root}"
            if name.strip() == "":
                return root
            return f"{name}.{root}"

        return LazyProvider(get_domain)

