#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuration commands must not run preparation or native validation callbacks."""
import os

import pytest

import _harness
from linktools.cntr.commands.config import ConfigCommand
from linktools.cntr.container import ContainerError
import linktools.cntr.commands._shared as cntr_shared


def _fresh_standalone_manager(tmp_path):
    _harness.install_deterministic_interaction()
    _harness._reset_global_config()
    data_path = tmp_path / "data"
    temp_path = tmp_path / "temp"
    os.environ["LINKTOOLS_PATH"] = str(tmp_path)
    os.environ["LINKTOOLS_DATA_PATH"] = str(data_path)
    os.environ["LINKTOOLS_TEMP_PATH"] = str(temp_path)

    from linktools.core._environ import Environ
    from linktools.cntr.manager import ContainerManager

    return ContainerManager(Environ(), name="aio")


def test_config_set_works_on_fresh_install_with_nothing_installed(tmp_path, monkeypatch):
    manager = _fresh_standalone_manager(tmp_path)
    assert manager.installed_state.get(resolve=False) == []
    monkeypatch.setattr(cntr_shared, "manager", manager)

    # Must not raise "No container installed".
    ConfigCommand().on_command_set(configs={"CNTR_HOST": "example.com"})
    assert manager.config.get("CNTR_HOST") == "example.com"


def test_config_list_works_on_fresh_install_with_nothing_installed(tmp_path, monkeypatch):
    manager = _fresh_standalone_manager(tmp_path)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    # Must not raise.
    ConfigCommand().on_command_list(names=[])


@pytest.mark.parametrize("subcommand,kwargs", [
    ("on_command_set", dict(configs={"DOCKER_HOST": "/var/run/docker.sock"})),
    ("on_command_get", dict(keys=["DOCKER_HOST"])),
    ("on_command_list", dict(names=[])),
    ("on_command_explain", dict(key="DOCKER_HOST")),
    ("on_command_validate", dict()),
    ("on_command_reload", dict()),
])
def test_config_subcommands_never_run_runtime_callbacks(monkeypatch, fresh_manager, subcommand, kwargs):
    def unexpected(*args, **kwargs):
        raise AssertionError("Configuration commands must remain read-only")

    for container in fresh_manager.containers.values():
        monkeypatch.setattr(container, "on_starting", unexpected)
        monkeypatch.setattr(container, "on_check", unexpected)

    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    getattr(ConfigCommand(), subcommand)(**kwargs)


@pytest.mark.parametrize("legacy_key,value", [("HTTP_PORT", "80"), ("AUTH_ENABLE", "false"),
                                             ("NGINX_DEFAULT_PORT", "81")])
def test_legacy_environment_does_not_block_unrelated_installed_container(
        tmp_path, monkeypatch, legacy_key, value):
    manager = _fresh_standalone_manager(tmp_path)
    manager.installed_state.add("lldap")
    monkeypatch.setattr(cntr_shared, "manager", manager)
    monkeypatch.setenv(legacy_key, value)
    ConfigCommand().on_command_list(names=[])
    assert {container.name for container in manager.compose_operations.select().project_containers} == {"lldap"}

    # An installed nginx must not silently ignore an earlier configuration.
    manager.installed_state.add("nginx")
    with pytest.raises(ContainerError, match=legacy_key):
        manager.compose_operations.select()
    manager.installed_state.remove("nginx")
    assert {container.name for container in manager.compose_operations.select().project_containers} == {"lldap"}


def test_root_domain_batch_update_validates_types_before_effective_policy(tmp_path, monkeypatch, capsys):
    from linktools.core import Config
    from linktools.errors import ConfigError

    manager = _fresh_standalone_manager(tmp_path)
    manager.installed_state.add("nginx")
    monkeypatch.setattr(cntr_shared, "manager", manager)
    manager.load_installed_config_metadata()
    manager.config.persist_many({"NGINX_HTTPS_ENABLED": True, "NGINX_ROOT_DOMAIN": "example.test"})
    command = ConfigCommand()
    command.on_command_set(configs={"NGINX_HTTPS_ENABLED": "false", "NGINX_ROOT_DOMAIN": "_"})
    assert manager.config.get("NGINX_HTTPS_ENABLED") is False
    assert manager.config.get("NGINX_ROOT_DOMAIN") == "_"
    nginx = manager.containers["nginx"]
    assert nginx.root_domain == "_"

    # Persisted values are individually valid even when the effective
    # combination cannot be consumed by HTTPS.
    command.on_command_set(configs={"NGINX_HTTPS_ENABLED": "true"})
    command.on_command_list(names=[], show_secret=True)
    assert "NGINX_ROOT_DOMAIN=_" in capsys.readouterr().out
    command.on_command_get(keys=["NGINX_ROOT_DOMAIN"], show_secret=True)
    assert "NGINX_ROOT_DOMAIN=_" in capsys.readouterr().out
    command.on_command_explain(key="NGINX_ROOT_DOMAIN", as_json=True)
    assert '"resolved_value": "_"' in capsys.readouterr().out
    command.on_command_validate()
    nginx.enable = False
    assert nginx.root_domain == "_"
    nginx.enable = True
    monkeypatch.setattr(nginx, "prepare_files", lambda *a, **kw: pytest.fail("invalid configuration prepared"))
    with Config.read_only_resolution():
        with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
            nginx.root_domain
    with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
        nginx.acme_ssl_domains
    with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
        nginx._rendered_site_files
    with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
        nginx.docker_compose
    with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
        manager.planner.plan("up")
    command.on_command_set(configs={"NGINX_ROOT_DOMAIN": "example.test"})
    assert nginx.root_domain == "example.test"


def test_nginx_domain_validates_consumed_root_using_nginx_policy(tmp_path):
    from types import SimpleNamespace
    from linktools.cntr.ext import Nginx
    from linktools.core import Config, ConfigField, ConfigSchema, DictSource
    from linktools.errors import ConfigError

    manager = _fresh_standalone_manager(tmp_path)
    manager.installed_state.add("nginx")
    manager.load_installed_config_metadata()
    manager.config.persist_many({"NGINX_HTTPS_ENABLED": True, "NGINX_ROOT_DOMAIN": "valid.example"})
    producer = SimpleNamespace(name="app", containers=manager.containers)
    config = Config(None, ConfigSchema(), [DictSource({
        "NGINX_ROOT_DOMAIN": "_", "NGINX_WILDCARD_DOMAIN_ENABLED": False,
    })])
    config.schema.define(ConfigField("SITE_DOMAIN", provider=Nginx.domain(producer)))
    with pytest.raises(ConfigError, match="Configure NGINX_ROOT_DOMAIN.*HTTPS"):
        config.get("SITE_DOMAIN")
    manager.config.set("NGINX_HTTPS_ENABLED", False)
    assert config.get("SITE_DOMAIN") == "_"
