#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repository metadata defines secret fields on the shared manager Config."""
import logging
import pytest

import _harness

_SECRET_VALUE = "credential-value-739102"


def _fresh_standalone_manager(tmp_path):
    import os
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


def _repo_with_secret_field(tmp_path, name="repo_secret"):
    repo_dir = tmp_path / name
    repo_dir.mkdir()
    (repo_dir / "container.py").write_text(
        "from linktools.core import ConfigField\n"
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n"
        "    @property\n"
        "    def fields(self):\n"
        "        return {'CREDENTIAL': ConfigField(secret=True)}\n",
        encoding="utf-8",
    )
    return repo_dir


def _install_repo_with_secret(tmp_path, name="repo_secret"):
    repo_dir = _repo_with_secret_field(tmp_path, name)
    manager = _fresh_standalone_manager(tmp_path)
    manager.repos.add(str(repo_dir))
    manager.installed_state.add(name)
    manager.prepare_installed_containers()
    return manager


def _repo_with_port_field(tmp_path, name, field_expr):
    repo_dir = tmp_path / name
    repo_dir.mkdir()
    (repo_dir / "container.py").write_text(
        "from linktools.core import ConfigField\n"
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n"
        "    @property\n"
        "    def fields(self):\n"
        "        return {'PORT': %s}\n" % field_expr,
        encoding="utf-8",
    )
    return repo_dir


def test_repo_field_is_defined_on_the_shared_manager_schema(tmp_path):
    # Third-party repository containers share the manager's own config
    # outright (no separate per-repository Config/schema) -- a repo-declared
    # field lands directly on Manager's schema, the same one every other
    # container (builtin or repo) resolves through.
    manager = _install_repo_with_secret(tmp_path)
    container = manager.containers["repo_secret"]
    assert container.config is manager.config
    assert manager.config.schema.get("CREDENTIAL").secret is True


def test_set_redacts_repo_only_secret(monkeypatch, tmp_path, caplog):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    with caplog.at_level(logging.INFO):
        ConfigCommand().on_command_set(configs={"CREDENTIAL": _SECRET_VALUE})

    messages = "\n".join(caplog.messages)
    assert _SECRET_VALUE not in messages
    assert "CREDENTIAL: ***" in messages


def test_get_default_redacts_repo_only_secret(monkeypatch, tmp_path, caplog):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    with caplog.at_level(logging.INFO):
        ConfigCommand().on_command_get(keys=["CREDENTIAL"], show_secret=False)

    messages = "\n".join(caplog.messages)
    assert _SECRET_VALUE not in messages
    assert "CREDENTIAL=***" in messages


def test_get_show_secret_reveals_repo_only_value(monkeypatch, tmp_path, capsys):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_get(keys=["CREDENTIAL"], show_secret=True)
    out = capsys.readouterr().out
    assert f"CREDENTIAL={_SECRET_VALUE}" in out


def test_explain_json_does_not_leak_repo_only_secret(monkeypatch, tmp_path, capsys):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_explain(key="CREDENTIAL", as_json=True)
    out = capsys.readouterr().out
    assert _SECRET_VALUE not in out


def test_explain_text_does_not_leak_repo_only_secret(monkeypatch, tmp_path, caplog):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    with caplog.at_level(logging.INFO):
        ConfigCommand().on_command_explain(key="CREDENTIAL", as_json=False)

    messages = "\n".join(caplog.messages)
    assert _SECRET_VALUE not in messages


def test_list_redacts_repo_only_secret(monkeypatch, tmp_path, caplog):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    with caplog.at_level(logging.INFO):
        ConfigCommand().on_command_list(names=[], show_secret=False)

    messages = "\n".join(caplog.messages)
    assert _SECRET_VALUE not in messages
    assert "CREDENTIAL=***" in messages


def test_validate_uses_repo_field_secret_and_never_prints_it(monkeypatch, tmp_path, capsys):
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_repo_with_secret(tmp_path)
    manager.config.persist("CREDENTIAL", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_validate(as_json=True)
    out = capsys.readouterr().out
    assert _SECRET_VALUE not in out


def test_shared_fields_follow_registration_order(tmp_path):
    from linktools.core import ConfigField, PromptProvider

    repo_a = _repo_with_port_field(tmp_path, "repo_a", "ConfigField(default=8000, secret=True)")
    repo_b = _repo_with_port_field(tmp_path, "repo_b", "ConfigField(default=9000, secret=False)")
    manager = _fresh_standalone_manager(tmp_path)
    manager.repos.add(str(repo_a))
    manager.repos.add(str(repo_b))
    manager.installed_state.add("repo_a", "repo_b")
    manager.prepare_installed_containers()
    first, second = manager.containers["repo_a"], manager.containers["repo_b"]
    first.register_fields()
    assert manager.config.get("PORT") == 8000
    assert manager.config.schema.get("PORT").secret is True
    second.register_fields()
    assert manager.config.get("PORT") == 9000
    assert manager.config.schema.get("PORT").secret is False

    # Independent equivalent providers are equally valid declarations.
    a = ConfigField("PORT", provider=PromptProvider(cached=True))
    b = ConfigField("PORT", provider=PromptProvider(cached=True))
    first.register_dynamic_config_field(a)
    second.register_dynamic_config_field(b)
    assert manager.config.schema.get("PORT") is b


def _plain_repo(tmp_path, name):
    repo_dir = tmp_path / name
    repo_dir.mkdir()
    (repo_dir / "container.py").write_text(
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n"
        "    pass\n",
        encoding="utf-8",
    )
    return repo_dir


def _install_two_plain_repos(tmp_path):
    repo_a = _plain_repo(tmp_path, "repo_a")
    repo_b = _plain_repo(tmp_path, "repo_b")
    manager = _fresh_standalone_manager(tmp_path)
    manager.repos.add(str(repo_a))
    manager.repos.add(str(repo_b))
    manager.installed_state.add("repo_a", "repo_b")
    manager.prepare_installed_containers()
    return manager


def test_get_stays_single_target_for_plain_manager_key_with_multiple_repos(monkeypatch, tmp_path, capsys):
    """Every container (builtin or third-party) shares the manager's own
    config outright, so an ordinary manager key must still resolve as a
    single target with two plain (no custom config) repos installed, not
    fan out into one row per installed repo."""
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_two_plain_repos(tmp_path)
    manager.config.persist("CNTR_HOST", "10.0.0.5")
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_get(keys=["CNTR_HOST"], show_secret=True)
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["CNTR_HOST=10.0.0.5"]


def test_explain_stays_single_target_for_plain_manager_key_with_multiple_repos(monkeypatch, tmp_path, capsys):
    import json

    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _install_two_plain_repos(tmp_path)
    manager.config.persist("CNTR_HOST", "10.0.0.5")
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_explain(key="CNTR_HOST", as_json=True)
    info = json.loads(capsys.readouterr().out)
    assert "targets" not in info
    assert info["resolved_value"] == "10.0.0.5"


def test_set_get_explain_validate_work_before_any_container_is_installed(monkeypatch, tmp_path, capsys):
    """`prepare_installed_containers()` raises when nothing is installed
    yet -- set/get/explain/validate must still work against Manager Config
    alone (e.g. setting CNTR_HOST as one of the very first commands run on a
    fresh install, before any repository/container has ever been added)."""
    import json

    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand

    manager = _fresh_standalone_manager(tmp_path)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    ConfigCommand().on_command_set(configs={"CNTR_HOST": "10.0.0.5"})
    ConfigCommand().on_command_get(keys=["CNTR_HOST"], show_secret=True)
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["CNTR_HOST=10.0.0.5"]

    ConfigCommand().on_command_explain(key="CNTR_HOST", as_json=True)
    info = json.loads(capsys.readouterr().out)
    assert info["resolved_value"] == "10.0.0.5"

    ConfigCommand().on_command_validate(as_json=True)
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True


def test_validate_reports_invalid_repo_secret_without_disclosure(monkeypatch, tmp_path, capsys):
    import json
    import pytest

    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.commands.config import ConfigCommand
    from linktools.cntr.container import ContainerError

    repo = _repo_with_port_field(tmp_path, "repo", "ConfigField(cast=int, secret=True)")
    manager = _fresh_standalone_manager(tmp_path)
    manager.repos.add(str(repo))
    manager.installed_state.add("repo")
    manager.config.persist("PORT", _SECRET_VALUE)
    monkeypatch.setattr(cntr_shared, "manager", manager)

    with pytest.raises(ContainerError):
        ConfigCommand().on_command_validate(as_json=True)
    output = capsys.readouterr().out
    assert _SECRET_VALUE not in output
    result = json.loads(output)
    assert result["valid"] is False
    assert [entry["key"] for entry in result["errors"]] == ["PORT"]
