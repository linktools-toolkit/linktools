# -*- coding: utf-8 -*-
"""Derived configuration aliases and declared defaults."""


def test_nginx_wildcard_domain_falls_back_to_default(fresh_manager):
    assert fresh_manager.config.get("NGINX_WILDCARD_DOMAIN_ENABLED") is False


def test_authelia_ldap_base_dn_uses_alias_target(fresh_manager):
    fresh_manager.config.set("LLDAP_BASE_DN", "dc=team,dc=internal")
    assert fresh_manager.config.get("AUTHELIA_LDAP_BASE_DN") == "dc=team,dc=internal"
