#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""``ct-cntr compose`` is a leaf command (not a command group) that renders
the final resolved Docker Compose model; the old compose up/restart/down/
status/config/validate subcommands are gone -- those live only at the root
and under ``ct-cntr compose``'s own --check/--format flags."""
import subprocess
import sys

import pytest

from linktools.cli import BaseCommand, BaseCommandGroup
from linktools.cntr.commands.compose import ComposeCommand
from linktools.cntr.container import ContainerError
from linktools.cntr.lifecycle.dispatcher import LifecycleDispatcher
from linktools.cntr.lifecycle.hooks import HookRegistry
import linktools.cntr.commands._shared as cntr_shared


def _record(manager, monkeypatch):
    from _harness import configure_builtin_inputs
    configure_builtin_inputs(manager)
    recorded = []

    def fake(*args, privilege=None, **kwargs):
        # ComposeRunner uses a resolved temporary file, not the container command adapter.
        command = args[args.index("config"):]
        recorded.append((tuple(manager.installed_state.get(resolve=True)), command))

        class _Proc:
            def check_call(self):
                return 0

        return _Proc()

    monkeypatch.setattr(manager.runtime, "create_docker_process", fake)
    monkeypatch.setattr(LifecycleDispatcher, "_invoke_callback", lambda self, func, context=None: None)
    monkeypatch.setattr(HookRegistry, "call", lambda self, phase, context=None, reverse=False: None)
    return recorded


class _Args:
    def __init__(self, names=None, with_dependencies=False, output_format=None, check=False):
        self.names = names or []
        self.with_dependencies = with_dependencies
        self.output_format = output_format
        self.check = check


def test_compose_is_a_leaf_command_not_a_group():
    command = ComposeCommand()
    assert isinstance(command, BaseCommand)
    assert not isinstance(command, BaseCommandGroup)


def test_compose_has_no_lifecycle_or_inspect_subcommands():
    for name in ("on_command_up", "on_command_restart", "on_command_down",
                "on_command_status", "on_command_config", "on_command_validate"):
        assert not hasattr(ComposeCommand, name)


def test_compose_no_names_renders_full_project(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args())

    assert len(recorded) == 1
    containers, args = recorded[0]
    assert set(c.name for c in containers) == set(c.name for c in fresh_manager.installed_state.get())
    assert args == ("config",)


def test_compose_one_container_converts_to_service(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(names=["portainer"]))

    containers, args = recorded[0]
    # Full installed project's --file set, not just the selected container.
    assert set(c.name for c in containers) == set(c.name for c in fresh_manager.installed_state.get())
    assert args[0] == "config"
    assert "portainer" in args


def test_compose_multi_container_stably_dedupes_services(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    project = fresh_manager.compose_operations.select().project_containers
    nginx = next(c for c in project if c.name == "nginx")
    lldap = next(c for c in project if c.name == "lldap")
    nginx.__dict__["services"] = {"shared": {}, "nginx-only": {}}
    lldap.__dict__["services"] = {"shared": {}, "lldap-only": {}}

    ComposeCommand().run(_Args(names=["nginx", "lldap"]))

    _, args = recorded[0]
    assert args == ("config", "shared", "nginx-only", "lldap-only")


def test_compose_with_dependencies_expands_selection(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(names=["authelia"], with_dependencies=True))

    _, args = recorded[0]
    assert "nginx" in args and "lldap" in args


@pytest.mark.parametrize("installed,waf", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("prefix,origin,override", [("172.22.222", "172.22.223", False), ("172.29.171", "172.29.172", True)])
def test_nginx_joins_safeline_tengine_network(monkeypatch, fresh_manager, installed, waf, prefix, origin, override):
    if not installed:
        fresh_manager.installed_state.remove("safeline")
    fresh_manager.config.set("NGINX_WAF_ENABLED", waf)
    if override:
        fresh_manager.config.set("SAFELINE_SUBNET_PREFIX", prefix)
        fresh_manager.config.set("SAFELINE_ORIGIN_SUBNET_PREFIX", origin)
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(names=["nginx"]))

    containers, args = recorded[0]
    assert args == ("config", "nginx")
    models = {container.name: container.docker_compose for container in containers}
    nginx = models["nginx"]
    assert "safeline-ce" not in nginx["networks"]
    networks = {}
    for model in models.values():
        networks.update((model or {}).get("networks", {}))
    attachments = nginx["services"]["nginx"]["networks"]
    assert "ipam" not in nginx["networks"]["nginx"]
    if installed:
        owners = [name for name, model in models.items()
                  if "safeline-ce" in (model or {}).get("networks", {})]
        assert owners == ["safeline"]
        assert set(attachments) == {"nginx", "safeline-origin"}
        assert attachments["safeline-origin"] == {"ipv4_address": origin + ".253"}
        assert "safeline-origin" not in nginx["networks"]
        assert networks["safeline-origin"]["internal"] is True
        assert networks["safeline-origin"]["ipam"]["config"] == [{"subnet": origin + ".0/24"}]
        assert networks["safeline-ce"]["ipam"]["config"] == [
            {"gateway": prefix + ".1", "subnet": prefix + ".0/24"},
        ]
        safeline = models["safeline"]["services"]
        assert "nginx" not in safeline
        assert f"SUBNET_PREFIX={prefix}" in safeline["safeline-mgt"]["environment"]
        assert safeline["safeline-mgt"]["networks"] == {
            "safeline-ce": {"ipv4_address": prefix + ".4"},
            "nginx": None,
        }
        assert all(set(spec["networks"]) == {"safeline-ce"}
                   for name, spec in safeline.items()
                   if name not in {"safeline-mgt", "safeline-tengine"})
        assert "nginx" not in models["safeline"]["networks"]
        assert safeline["safeline-tengine"]["networks"] == {
            "safeline-ce": {"ipv4_address": prefix + ".254"},
            "safeline-origin": {"ipv4_address": origin + ".254"},
        }
        assert "ports" not in safeline["safeline-tengine"]
        assert all("network_mode" not in spec for spec in safeline.values())
    else:
        assert "safeline" not in models
        assert set(attachments) == {"nginx"}
        assert not {"safeline-ce", "safeline-origin"} & networks.keys()


def test_compose_format_json_is_forwarded(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(output_format="json"))

    _, args = recorded[0]
    assert "--format" in args and "json" in args


def test_nginx_joins_safeline_network_when_installed_as_dependency(monkeypatch, fresh_manager):
    fresh_manager.installed_state.remove(*fresh_manager.containers)
    fresh_manager.installed_state.add("portainer")
    monkeypatch.setattr(type(fresh_manager.containers["portainer"]), "dependencies",
                        property(lambda self: ["safeline"]))
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(names=["nginx"]))

    containers, _ = recorded[0]
    models = {container.name: container.docker_compose for container in containers}
    assert fresh_manager.installed_state.load_names() == ["portainer"]
    assert set(models) == {"nginx", "safeline", "portainer"}
    assert "safeline-ce" not in models["nginx"]["networks"]
    origin = fresh_manager.config.get("SAFELINE_ORIGIN_SUBNET_PREFIX")
    networks = models["nginx"]["services"]["nginx"]["networks"]
    assert set(networks) == {"nginx", "safeline-origin"}
    assert networks["safeline-origin"] == {"ipv4_address": origin + ".253"}
    assert set(models["safeline"]["services"]["safeline-tengine"]["networks"]) == {
        "safeline-ce", "safeline-origin",
    }
    assert {"safeline-ce", "safeline-origin"} <= models["safeline"]["networks"].keys()


def test_compose_check_uses_quiet_flag(monkeypatch, fresh_manager):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    recorded = _record(fresh_manager, monkeypatch)

    ComposeCommand().run(_Args(check=True))

    _, args = recorded[0]
    assert args[:2] == ("config", "--quiet")


def test_compose_check_and_format_are_mutually_exclusive(fresh_manager, monkeypatch):
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    with pytest.raises(ContainerError):
        ComposeCommand().run(_Args(check=True, output_format="json"))


def test_bare_config_shows_help_and_never_executes_compose():
    """Bare ``ct-cntr config`` is a real command group now: no bare-command
    fallback to Compose rendering, no deprecation warning, and no Compose
    YAML on stdout (a fresh interpreter, so a rendered YAML document
    would prove Compose actually ran)."""
    result = subprocess.run(
        [sys.executable, "-m", "linktools.cntr", "config"],
        capture_output=True, text=True,
    )
    assert "deprecated" not in result.stderr
    assert "deprecated" not in result.stdout
    assert "services:" not in result.stdout


def test_safeline_internal_tokens_are_shared_and_persisted(fresh_manager, tmp_path):
    from _harness import make_manager

    def tokens(manager):
        services = manager.containers["safeline"].docker_compose["services"]

        def env(service, name):
            return dict(item.split("=", 1) for item in services["safeline-" + service]["environment"])[name]

        detector = env("detector", "DETECTOR_MGMT_TOKEN")
        assert all(env(name, "DETECTOR_MGMT_TOKEN") == detector for name in ("luigi", "fvm"))
        management = env("mgt", "MGT_INTERNAL_TOKEN")
        assert env("tengine", "TCD_MGT_TOKEN") == management
        assert detector != management
        assert all(len(bytes.fromhex(token)) == 32 for token in (detector, management))
        return detector, management

    original = tokens(fresh_manager)
    assert tokens(make_manager(tmp_path / "data", tmp_path / "temp")) == original
