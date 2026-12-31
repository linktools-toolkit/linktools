# -*- coding: utf-8 -*-
"""`ct-cntr config list` (no container names) must not force-resolve every
schema-declared manager field -- only ones actually configured.

Regression: on_command_list's "add everything else" fallback used
`manager.config.keys()`, which (per Config.keys()) includes every
schema-declared field name whether or not it has ever been set. So a
manager-level field nothing has configured yet (e.g. DOCKER_DOWNLOAD_PATH -- a
cached=True PromptProvider field almost nothing actually reads) got
force-resolved by `config list` merely because it's *possible* to configure,
prompting for it in a real terminal even though the user never asked to set
it. `persisted_keys()` (only already-persisted keys) fixes this.
"""
from linktools.cntr.commands.config import ConfigCommand
import linktools.cntr.commands._shared as cntr_shared


def test_persisted_keys_excludes_unconfigured_manager_fields(fresh_manager):
    assert "DOCKER_DOWNLOAD_PATH" not in fresh_manager.config.persisted_keys()
    # Sanity: it IS a real, resolvable schema field (just not yet configured).
    assert "DOCKER_DOWNLOAD_PATH" in fresh_manager.config.keys()


def test_persisted_keys_includes_explicitly_set_fields(fresh_manager):
    fresh_manager.config.persist("DOCKER_DOWNLOAD_PATH", "/srv/downloads")
    assert "DOCKER_DOWNLOAD_PATH" in fresh_manager.config.persisted_keys()


def test_config_list_does_not_prompt_for_unconfigured_manager_fields(monkeypatch, fresh_manager):
    import linktools.rich as rich
    real_prompt = rich.prompt

    def fail_if_docker_download_path(message, *a, **kw):
        if message == "DOCKER_DOWNLOAD_PATH":
            raise AssertionError("config list must not prompt for an unconfigured, never-set manager field")
        return real_prompt(message, *a, **kw)

    monkeypatch.setattr(rich, "prompt", fail_if_docker_download_path)
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    config_command = ConfigCommand()

    # Must not raise.
    config_command.on_command_list(names=[])


def test_config_list_still_shows_persisted_manager_fields(monkeypatch, fresh_manager, capsys):
    fresh_manager.config.persist("DOCKER_DOWNLOAD_PATH", "/srv/downloads")
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    config_command = ConfigCommand()

    config_command.on_command_list(names=[], show_secret=True)
    out = capsys.readouterr().out
    assert "DOCKER_DOWNLOAD_PATH=/srv/downloads" in out


def test_config_list_does_not_resolve_lazy_or_dns_provider(monkeypatch, fresh_manager, capsys):
    from linktools.core import ConfigField, LazyProvider

    calls = []
    nginx = fresh_manager.containers["nginx"]
    nginx.__dict__["fields"] = dict(nginx.fields, UNUSED_LAZY=ConfigField(provider=LazyProvider(lambda r: calls.append(True))))
    fresh_manager.config.unset("ACME_DNS_API")
    fresh_manager.config.remove("ACME_DNS_API")
    def fail_dns(*args):
        raise AssertionError("list selected DNS provider")
    monkeypatch.setattr(nginx, "_prompt_acme_dns_api", fail_dns)
    fresh_manager.config.persist("UNUSED_DNS_PLACEHOLDER", "value")
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    ConfigCommand().on_command_list(names=[], show_secret=True)
    assert calls == []
    assert "UNUSED_DNS_PLACEHOLDER=value" in capsys.readouterr().out


def test_builtin_secret_metadata_does_not_generate_credentials(monkeypatch, fresh_manager):
    from linktools import utils

    def fail(*args, **kwargs):
        raise AssertionError("metadata generated credentials")

    monkeypatch.setattr(utils, "random_string", fail)
    for name, keys in {
        "lldap": ("LLDAP_ADMIN_PASSWORD",),
        "authelia": ("AUTHELIA_LDAP_PASSWORD", "AUTHELIA_OIDC_CLIENT_SECRET"),
        "safeline": ("SAFELINE_POSTGRES_PASSWORD", "SAFELINE_API_TOKEN"),
        "flare": ("FLARE_PASSWORD",),
    }.items():
        container = fresh_manager.containers[name]
        container.__dict__.pop("fields", None)
        assert all(container.fields[key].secret for key in keys)
