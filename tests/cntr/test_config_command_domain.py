#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""``ct-cntr config get/explain/validate``: config's own
command domain, distinct from `compose config`/`compose validate` -- config
validate must never run `docker compose config`."""
import json

import pytest

import linktools.cntr.commands._shared as cntr_shared
from linktools.cntr.commands.config import ConfigCommand
from linktools.cntr.container import ContainerError


@pytest.fixture(autouse=True)
def _patch_shared_manager(fresh_manager, monkeypatch):
    # ConfigCommand's subcommand methods read the module-level `_shared.manager`
    # singleton, not whatever fixture happens to be passed in -- every command
    # test in this file needs it pointed at the isolated fresh_manager.
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)


def test_get_prints_resolved_value(fresh_manager, capsys):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    ConfigCommand().on_command_get(keys=["CNTR_HOST"], show_secret=True)
    assert "CNTR_HOST=10.0.0.5" in capsys.readouterr().out


def test_get_supports_multiple_keys(fresh_manager, capsys):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    fresh_manager.config.persist("DOCKER_USER", "alice")
    ConfigCommand().on_command_get(keys=["CNTR_HOST", "DOCKER_USER"], show_secret=True)
    out = capsys.readouterr().out
    assert "CNTR_HOST=10.0.0.5" in out
    assert "DOCKER_USER=alice" in out


def test_explain_reports_source_and_resolved_value(fresh_manager):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    info = fresh_manager.config.explain("CNTR_HOST")
    assert info["resolved_value"] == "10.0.0.5"
    assert info["selected_source"] == "persistent"


def test_explain_json_output_is_serializable(fresh_manager, capsys):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    ConfigCommand().on_command_explain(key="CNTR_HOST", as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["resolved_value"] == "10.0.0.5"


def test_validate_passes_when_all_persisted_values_are_well_typed(fresh_manager):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    ConfigCommand().on_command_validate()  # must not raise


def test_validate_json_reports_valid_true_when_clean(fresh_manager, capsys):
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    ConfigCommand().on_command_validate(as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["errors"] == []


def test_validate_raises_on_a_malformed_persisted_value(fresh_manager):
    from linktools.core import ConfigField

    # A synthetic field with a real numeric cast: most built-in cntr fields
    # use permissive string/path casts that never fail on arbitrary text, so
    # this is the only reliable way to exercise a cast failure.
    fresh_manager.config.define(ConfigField(name="TEST_PORT", cast=int))
    store = fresh_manager.environ._config_store
    store.set("container.TEST_PORT", "not-a-number")
    fresh_manager.config.reload()

    with pytest.raises(ContainerError):
        ConfigCommand().on_command_validate()


def test_validate_does_not_invoke_docker_compose(fresh_manager, monkeypatch):
    """config validate must never run `docker compose
    config` -- that's compose validate's job."""
    def fail(*a, **k):
        raise AssertionError("config validate must not create a docker compose process")

    monkeypatch.setattr(fresh_manager.runtime, "create_docker_compose_process", fail)
    fresh_manager.config.persist("CNTR_HOST", "10.0.0.5")
    ConfigCommand().on_command_validate()


def test_validate_does_not_prompt_for_unconfigured_fields(fresh_manager, monkeypatch):
    import linktools.rich as rich

    def fail(*a, **k):
        raise AssertionError("config validate must not prompt for an unconfigured field")

    monkeypatch.setattr(rich, "prompt", fail)
    monkeypatch.setattr(rich, "choose", fail)
    ConfigCommand().on_command_validate()  # DOCKER_DOWNLOAD_PATH etc. are unset; must not prompt


def test_unknown_key_round_trips_without_a_schema_field(fresh_manager, capsys):
    ConfigCommand().on_command_set(configs={"UNDECLARED": "value"})
    assert fresh_manager.config.schema.get("UNDECLARED") is None
    ConfigCommand().on_command_get(keys=["UNDECLARED"], show_secret=True)
    assert capsys.readouterr().out == "UNDECLARED=value\n"
    ConfigCommand().on_command_explain(key="UNDECLARED", as_json=True)
    assert json.loads(capsys.readouterr().out)["resolved_value"] == "value"
    ConfigCommand().on_command_validate(as_json=True)
    assert json.loads(capsys.readouterr().out) == {"valid": True, "errors": []}


def test_get_missing_unknown_key_raises():
    from linktools.errors import ConfigNotFoundError

    with pytest.raises(ConfigNotFoundError):
        ConfigCommand().on_command_get(keys=["UNDECLARED_MISSING"])


def test_validate_checks_raw_persisted_value_under_runtime_override(fresh_manager):
    from linktools.core import ConfigField

    fresh_manager.config.define(ConfigField(name="TEST_PORT", cast=int))
    fresh_manager.config.persist("TEST_PORT", "invalid")
    fresh_manager.config.set("TEST_PORT", 8080)
    with pytest.raises(ContainerError):
        ConfigCommand().on_command_validate()


def test_migrate_renamed_configuration_preserves_values(fresh_manager, capsys):
    fresh_manager.config.persist("HOST", "old-host.test")
    fresh_manager.config.remove("DOCKER_SUDO_ENABLED")
    fresh_manager.config.persist("DOCKER_TYPE", "docker-rootless")
    fresh_manager.config.persist("SERVICE_RESTART_POLICY", "always")
    fresh_manager.config.persist("SERVICE_LOG_DRIVER", "local")
    fresh_manager.config.persist("SERVICE_LOG_MAX_SIZE", "20m")
    fresh_manager.config.persist("NGINX_AUTH_ENABLE", False)
    fresh_manager.config.persist("NGINX_WAF_ENABLE", True)
    fresh_manager.config.persist("NGINX_ROOT_DOMAIN", "example.test")
    command = ConfigCommand()
    command.on_command_list(names=[], show_secret=True)
    assert "NGINX_AUTH_ENABLE=False" in capsys.readouterr().out
    command.on_command_get(keys=["NGINX_WAF_ENABLE"], show_secret=True)
    assert "NGINX_WAF_ENABLE=True" in capsys.readouterr().out
    command.on_command_explain(key="HOST", as_json=True)
    assert json.loads(capsys.readouterr().out)["resolved_value"] == "old-host.test"
    command.on_command_set(configs={"NGINX_ROOT_DOMAIN": "example.test"})
    with pytest.raises(ContainerError, match="Renamed configuration keys"):
        fresh_manager.compose_operations.select()
    with pytest.raises(ContainerError, match="Renamed configuration keys"):
        fresh_manager.prepare_installed_containers()
    command.on_command_migrate()
    fresh_manager.compose_operations.select()
    assert fresh_manager.config.get("CNTR_HOST") == "old-host.test"
    assert fresh_manager.config.get("DOCKER_SUDO_ENABLED") is False
    assert fresh_manager.config.get("COMPOSE_RESTART") == "always"
    assert fresh_manager.config.get("COMPOSE_LOGGING") == {"driver": "local", "options": {"max-size": "20m"}}
    assert fresh_manager.config.get("NGINX_AUTH_ENABLED") is False
    assert fresh_manager.config.get("NGINX_WAF_ENABLED") is True
    assert fresh_manager.config.get("NGINX_ROOT_DOMAIN") == "example.test"
    assert "NGINX_AUTH_ENABLE" not in fresh_manager.config.persisted_keys()
    assert "NGINX_WAF_ENABLE" not in fresh_manager.config.persisted_keys()



def test_mapping_configuration_prints_json(fresh_manager, capsys):
    fresh_manager.config.persist("COMPOSE_LOGGING", {"driver": "local", "options": {"max-size": "20m"}})
    ConfigCommand().on_command_get(keys=["COMPOSE_LOGGING"], show_secret=True)
    content = capsys.readouterr().out.strip().split("=", 1)[1]
    assert json.loads(content) == {"driver": "local", "options": {"max-size": "20m"}}



def test_migrate_conflicting_values_rolls_back_complete_batch(fresh_manager):
    from linktools.cntr._migrate import migrate_config_values
    from linktools.errors import ConfigError

    config = fresh_manager.config
    config.persist_many({"HOST": "legacy.host", "NGINX_AUTH_ENABLE": False, "NGINX_AUTH_ENABLED": True})
    with pytest.raises(ConfigError, match="conflicting config keys"):
        migrate_config_values(config)
    assert config.persisted_value("HOST") == "legacy.host"
    assert config.persisted_value("NGINX_AUTH_ENABLE") is False
    assert config.persisted_value("NGINX_AUTH_ENABLED") is True
    assert "CNTR_HOST" not in config.persisted_keys()
