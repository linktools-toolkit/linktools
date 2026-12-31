#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""create_docker_process must actually connect to a configured DOCKER_HOST.

Regression: DOCKER_HOST was registered as a config option (and shown by
`ct-cntr config list`), but create_docker_process() never passed it to the
docker CLI in any form -- `ct-cntr config set DOCKER_HOST=tcp://...`
had no effect on which daemon commands actually ran against.

The built-in default ("/var/run/docker.sock") is left unexpressed so
docker-rootless's own `docker context` resolution (which the plain default
string does not itself describe) is not overridden by accident.
"""
import pytest


def _record(monkeypatch, manager):
    calls = []
    monkeypatch.setattr(manager.runtime, "create_process", lambda *a, **k: calls.append(a))
    return calls


def _override_docker_host(monkeypatch, manager, value):
    # Wraps (not replaces) config.get: docker_sudo_enabled is a plain
    # property now (not cached), so it also resolves through
    # config.get() on every access -- a blanket replacement intercepts
    # that too, not just the DOCKER_HOST read this is meant to override.
    original_get = manager.config.get

    def fake_get(key, type=None, default=None):
        if key == "DOCKER_HOST":
            return value
        return original_get(key, type=type, default=default)

    monkeypatch.setattr(manager.config, "get", fake_get)


def test_default_docker_host_emits_no_explicit_host_arg(fresh_manager, monkeypatch):
    fresh_manager.config.set("DOCKER_SUDO_ENABLED", True)
    calls = _record(monkeypatch, fresh_manager)

    fresh_manager.runtime.create_docker_process("ps")

    assert calls == [("docker", "ps")]


@pytest.mark.parametrize("docker_sudo_enabled,flag", [
    (True, "-H"),
    (False, "-H"),
])
def test_custom_docker_host_is_passed_to_the_cli(fresh_manager, monkeypatch, docker_sudo_enabled, flag):
    fresh_manager.config.set("DOCKER_SUDO_ENABLED", docker_sudo_enabled)
    _override_docker_host(monkeypatch, fresh_manager, "tcp://10.0.0.1:2376")
    calls = _record(monkeypatch, fresh_manager)

    fresh_manager.runtime.create_docker_process("ps")

    assert calls == [("docker", flag, "tcp://10.0.0.1:2376", "ps")]


def test_bare_socket_path_gets_a_unix_scheme(fresh_manager, monkeypatch):
    fresh_manager.config.set("DOCKER_SUDO_ENABLED", True)
    _override_docker_host(monkeypatch, fresh_manager, "/custom/docker.sock")
    calls = _record(monkeypatch, fresh_manager)

    fresh_manager.runtime.create_docker_process("ps")

    assert calls == [("docker", "-H", "unix:///custom/docker.sock", "ps")]


@pytest.mark.parametrize("docker_sudo_enabled", [True, False])
@pytest.mark.parametrize("configured,display,args", [
    (None, "/var/run/docker.sock", ()),
    ("", "/var/run/docker.sock", ()),
    ("/var/run/docker.sock", "/var/run/docker.sock", ()),
    ("unix:///var/run/docker.sock", "/var/run/docker.sock", ("-H", "unix:///var/run/docker.sock")),
    ("/custom/docker.sock", "/custom/docker.sock", ("-H", "unix:///custom/docker.sock")),
    ("tcp://daemon.example:2376", "daemon.example:2376", ("-H", "tcp://daemon.example:2376")),
    ("ssh://docker@daemon.example", "docker@daemon.example", ("-H", "ssh://docker@daemon.example")),
])
def test_display_host_and_connection_endpoint_keep_distinct_semantics(
        fresh_manager, monkeypatch, docker_sudo_enabled, configured, display, args):
    fresh_manager.config.set("DOCKER_SUDO_ENABLED", docker_sudo_enabled)
    _override_docker_host(monkeypatch, fresh_manager, configured)

    assert fresh_manager.container_host == display
    spec = fresh_manager.runtime.docker_args("ps")
    assert spec.args == ("docker", *args, "ps")
    assert spec.privilege is docker_sudo_enabled


@pytest.mark.parametrize("system", ["linux", "darwin"])
@pytest.mark.parametrize("enabled", [False, True])
def test_nonroot_docker_sudo_choice_controls_displayed_command(tmp_path, monkeypatch, system, enabled):
    from linktools.cntr.manager import ContainerManager
    from test_config_no_on_prepare import _fresh_standalone_manager

    monkeypatch.setattr(ContainerManager, "system", system)
    monkeypatch.setattr(ContainerManager, "uid", 1000)
    manager = _fresh_standalone_manager(tmp_path)
    calls = []

    def confirm(prompt, **kwargs):
        calls.append(prompt)
        return enabled

    monkeypatch.setattr("linktools.rich.confirm", confirm)
    spec = manager.runtime.docker_args("ps")
    assert calls == ["DOCKER_SUDO_ENABLED"]
    assert manager.config.persisted_value("DOCKER_SUDO_ENABLED") is enabled
    assert spec.privilege is enabled
    args = manager.runtime.display_args(spec)
    assert args[0] == ("sudo" if enabled else "docker")
    assert args[-2:] == ("docker", "ps")


@pytest.mark.parametrize("system,uid", [("linux", 0), ("darwin", 0), ("windows", 1000)])
def test_sudo_not_requested_when_platform_or_uid_never_uses_it(tmp_path, monkeypatch, system, uid):
    from linktools.cntr.manager import ContainerManager
    from test_config_no_on_prepare import _fresh_standalone_manager

    monkeypatch.setattr(ContainerManager, "system", system)
    monkeypatch.setattr(ContainerManager, "uid", uid)
    manager = _fresh_standalone_manager(tmp_path)
    monkeypatch.setattr("linktools.rich.confirm", lambda *a, **kw: pytest.fail("unnecessary sudo prompt"))
    assert manager.runtime.display_args(manager.runtime.docker_args("ps")) == ("docker", "ps")
