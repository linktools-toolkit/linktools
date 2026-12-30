# -*- coding: utf-8 -*-
"""Tests for the new Config Schema/Sources/Resolver.

Standalone build ( 07); the legacy Config stays until cntr's DSL migrates to it
( 08). Exercises source precedence, casting/validation, cycle detection,
secret masking in explain, and multi-instance isolation.
"""
import os

import pytest

from linktools.core import (
    Config, ConfigField, ConfigSchema, ConfigResolver,
    EnvironmentSource, RuntimeOverrideSource, DefaultSource, LazyProvider,
)
from linktools.errors import (
    ConfigCastError, ConfigFieldError, ConfigValidationError, ConfigNotFoundError, ConfigCycleError,
)
from linktools.types import MISSING


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #

def test_sources_isolate():
    ro = RuntimeOverrideSource()
    ro.set("K", "rt")
    assert ro.get("K") == ("rt", True)
    other = RuntimeOverrideSource()
    assert other.get("K") == (MISSING, False)  # independent instance


def test_environment_source_reads_os_environ(monkeypatch):
    monkeypatch.setenv("LT_FOO", "bar")
    src = EnvironmentSource((os.environ, "LT_"))
    assert src.get("FOO") == ("bar", True)
    assert src.get("NOPE") == (MISSING, False)


# --------------------------------------------------------------------------- #
# Schema / precedence
# --------------------------------------------------------------------------- #

def test_default_when_nothing_else_provides():
    schema = ConfigSchema().define(ConfigField(name="HOST", default="localhost"))
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])
    assert r.resolve("HOST").value == "localhost"


def test_environment_beats_default(monkeypatch):
    monkeypatch.setenv("LT_HOST", "env-host")
    schema = ConfigSchema().define(ConfigField(name="HOST", default="localhost"))
    r = ConfigResolver(schema, sources=[
        EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    res = r.resolve("HOST")
    assert res.value == "env-host"
    assert res.source_name == "environment"


def test_runtime_override_beats_environment(monkeypatch):
    monkeypatch.setenv("LT_HOST", "env")
    schema = ConfigSchema().define(ConfigField(name="HOST", default="def"))
    ro = RuntimeOverrideSource()
    ro.set("HOST", "runtime")
    r = ConfigResolver(schema, sources=[ro, EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    assert r.resolve("HOST").value == "runtime"
    assert r.resolve("HOST").source_name == "runtime-override"


def test_precedence_order_is_first_wins(monkeypatch):
    # : EnvironmentSource > RuntimeOverride > Persistent > File > Default.
    monkeypatch.setenv("LT_K", "from-env")
    schema = ConfigSchema().define(ConfigField(name="K", default="def"))
    ro = RuntimeOverrideSource(); ro.set("K", "from-runtime")
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), ro, DefaultSource(schema)])
    assert r.resolve("K").value == "from-env"  # environment wins over runtime


def test_unknown_key_raises_not_found():
    schema = ConfigSchema()
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])
    with pytest.raises(ConfigNotFoundError):
        r.resolve("NOPE")


def test_aliases_resolve(monkeypatch):
    monkeypatch.setenv("LT_OLD", "v")
    schema = ConfigSchema().define(ConfigField(name="NEW", aliases=("OLD",), default="d"))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    assert r.resolve("NEW").value == "v"  # found via alias OLD


def test_redefining_field_removes_stale_aliases():
    schema = ConfigSchema().define(ConfigField(name="NEW", aliases=("OLD",), default="first"))
    schema.define(ConfigField(name="NEW", aliases=("CURRENT",), default="second"))
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])

    with pytest.raises(ConfigNotFoundError):
        r.resolve("OLD")
    assert r.resolve("CURRENT").value == "second"


def test_define_rejects_empty_name():
    schema = ConfigSchema()
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name=""))


def test_define_rejects_empty_alias():
    schema = ConfigSchema()
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="A", aliases=("",)))


def test_define_rejects_self_alias():
    schema = ConfigSchema()
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="A", aliases=("A",)))


def test_define_rejects_duplicate_alias_on_same_field():
    schema = ConfigSchema()
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="A", aliases=("X", "X")))


def test_define_rejects_alias_colliding_with_existing_canonical_name():
    schema = ConfigSchema()
    schema.define(ConfigField(name="B"))
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="A", aliases=("B",)))


def test_define_rejects_canonical_name_colliding_with_existing_alias():
    schema = ConfigSchema()
    schema.define(ConfigField(name="A", aliases=("B",)))
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="B"))


def test_define_rejects_alias_already_claimed_by_another_field():
    schema = ConfigSchema()
    schema.define(ConfigField(name="A", aliases=("X",)))
    with pytest.raises(ConfigFieldError):
        schema.define(ConfigField(name="C", aliases=("X",)))


def test_define_allows_redefining_same_field_keeping_its_own_alias():
    schema = ConfigSchema()
    schema.define(ConfigField(name="A", aliases=("X",), default="first"))
    # Not a collision: A is redefining itself, still claiming its own alias.
    schema.define(ConfigField(name="A", aliases=("X",), default="second"))
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])
    assert r.resolve("A").value == "second"
    assert r.resolve("X").value == "second"


def test_resolver_get_does_not_swallow_provider_errors():
    schema = ConfigSchema().define(ConfigField(name="BROKEN", provider=LazyProvider(lambda r: 1 / 0)))
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])

    with pytest.raises(ZeroDivisionError):
        r.get("BROKEN")


# --------------------------------------------------------------------------- #
# Cast / validate
# --------------------------------------------------------------------------- #

def test_cast_applied(monkeypatch):
    monkeypatch.setenv("LT_PORT", "8080")
    schema = ConfigSchema().define(ConfigField(name="PORT", default=0, cast=int))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    assert r.resolve("PORT").value == 8080


def test_cast_failure_raises_config_cast_error(monkeypatch):
    monkeypatch.setenv("LT_PORT", "not-an-int")
    schema = ConfigSchema().define(ConfigField(name="PORT", cast=int))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_"))])
    with pytest.raises(ConfigCastError):
        r.resolve("PORT")


def test_validator_failure_raises(monkeypatch):
    monkeypatch.setenv("LT_PORT", "99999")
    schema = ConfigSchema().define(
        ConfigField(name="PORT", cast=int, validator=lambda v: 0 < v < 65536))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_"))])
    with pytest.raises(ConfigValidationError):
        r.resolve("PORT")


# --------------------------------------------------------------------------- #
# explain -- secret never exposed
# --------------------------------------------------------------------------- #

def test_explain_reports_source_and_candidates(monkeypatch):
    monkeypatch.setenv("LT_HOST", "env-host")
    schema = ConfigSchema().define(ConfigField(name="HOST", default="localhost"))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    info = r.explain("HOST")
    assert info["resolved_value"] == "env-host"
    assert info["selected_source"] == "environment"
    assert info["secret"] is False
    assert isinstance(info["all_candidates"], list)


def test_explain_masks_secret_value(monkeypatch):
    # : a secret field must not expose its raw value in explain.
    monkeypatch.setenv("LT_TOKEN", "supersecret")
    schema = ConfigSchema().define(ConfigField(name="TOKEN", secret=True, default="x"))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    info = r.explain("TOKEN")
    assert info["secret"] is True
    assert info["resolved_value"] != "supersecret"
    assert info["raw_value"] != "supersecret"
    assert "***" in str(info["resolved_value"])


def test_explain_masks_every_secret_candidate_not_just_the_selected_one(monkeypatch):
    """A secret field with more than one source holding a value must not
    leak the raw value of any non-selected candidate either -- only the
    winning source's value used to be redacted."""
    monkeypatch.setenv("LT_TOKEN", "env-secret")
    schema = ConfigSchema().define(
        ConfigField(name="TOKEN", secret=True, aliases=("OLD_TOKEN",), default="x"))
    runtime = RuntimeOverrideSource()
    runtime.set("OLD_TOKEN", "runtime-secret")
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), runtime, DefaultSource(schema)])
    info = r.explain("TOKEN")

    import json
    payload = json.dumps(info, default=str)
    assert "env-secret" not in payload
    assert "runtime-secret" not in payload
    for candidate in info["all_candidates"]:
        assert candidate["raw"] == "***"


# --------------------------------------------------------------------------- #
# Cycle detection via Alias provider
# --------------------------------------------------------------------------- #

def test_alias_cycle_detected():
    from linktools.core import AliasProvider
    schema = ConfigSchema()
    schema.define(ConfigField(name="A", provider=AliasProvider("B")))
    schema.define(ConfigField(name="B", provider=AliasProvider("A")))
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])
    with pytest.raises(ConfigCycleError):
        r.resolve("A")


# --------------------------------------------------------------------------- #
# reload clears runtime override by default
# --------------------------------------------------------------------------- #

def test_runtime_override_clear():
    ro = RuntimeOverrideSource()
    ro.set("K", "v")
    ro.clear()
    assert ro.get("K") == (MISSING, False)


# --------------------------------------------------------------------------- #
# -4: explain unknown/missing keys + get/require semantics
# --------------------------------------------------------------------------- #

def test_explain_unknown_persistent_key():
    # Key present in a source but not defined in the schema.
    schema = ConfigSchema()
    ro = RuntimeOverrideSource(); ro.set("DYNAMIC", "rt-val")
    r = ConfigResolver(schema, sources=[ro])
    info = r.explain("DYNAMIC")
    assert info["unknown"] is True
    assert info["resolved_value"] == "rt-val"
    assert info["selected_source"] == "runtime-override"
    assert "key is not defined in schema" in info["warnings"]
    assert info["secret"] is False          # field is None -> must not crash


def test_explain_unknown_env_key(monkeypatch):
    monkeypatch.setenv("LT_DYNAMIC", "from-env")
    schema = ConfigSchema()
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_"))])
    info = r.explain("DYNAMIC")
    assert info["unknown"] is True
    assert info["resolved_value"] == "from-env"
    assert info["selected_source"] == "environment"


def test_explain_missing_key_reports_not_found():
    schema = ConfigSchema()
    r = ConfigResolver(schema, sources=[DefaultSource(schema)])
    info = r.explain("DOES_NOT_EXIST")
    assert info["found"] is False
    assert info["unknown"] is True
    assert info["resolved_value"] is MISSING
    assert info["all_candidates"] == []


def test_explain_known_key_has_no_unknown_warning(monkeypatch):
    monkeypatch.setenv("LT_HOST", "h")
    schema = ConfigSchema().define(ConfigField(name="HOST", default="d"))
    r = ConfigResolver(schema, sources=[EnvironmentSource((os.environ, "LT_")), DefaultSource(schema)])
    info = r.explain("HOST")
    assert info["unknown"] is False
    assert info["warnings"] == []


def _config():
    schema = ConfigSchema()
    return Config(environ=None, schema=schema,
                  sources=[RuntimeOverrideSource(), DefaultSource(schema)])


def test_keys_include_persistent_values(tmp_path):
    # config.persist() writes through PersistentSource; keys() must list it
    # (it used to miss PersistentSource because it only checked _data/_ns).
    from linktools.core import ConfigStore, PersistentSource
    store = ConfigStore(tmp_path / "settings.json")
    schema = ConfigSchema()
    config = Config(environ=None, schema=schema,
                    sources=[PersistentSource(store, "main"), DefaultSource(schema)])
    config.persist("MY_KEY", "value")
    assert config.get("MY_KEY") == "value"
    assert "MY_KEY" in config.keys()


def test_get_missing_without_default_raises():
    cfg = _config()
    with pytest.raises(ConfigNotFoundError):
        cfg.get("NOPE")


def test_get_missing_with_default_returns_default():
    cfg = _config()
    assert cfg.get("NOPE", default="fallback") == "fallback"


def test_require_missing_raises():
    cfg = _config()
    with pytest.raises(ConfigNotFoundError):
        cfg.require("NOPE")


def test_require_present_returns_value():
    schema = ConfigSchema().define(ConfigField(name="HOST", default="localhost"))
    cfg = Config(environ=None, schema=schema, sources=[DefaultSource(schema)])
    assert cfg.require("HOST") == "localhost"


def test_environ_debug_is_bool():
    from linktools.core import environ
    assert isinstance(environ.debug, bool)


def test_peek_and_explain_do_not_invoke_unconfigured_provider():
    config = _config()
    calls = []
    config.update_defaults(OPTION=ConfigField(provider=LazyProvider(lambda r: calls.append(True) or "value")))
    with pytest.raises(ConfigNotFoundError):
        config.peek("OPTION")
    info = config.explain("OPTION")
    assert info["unknown"] is False and info["found"] is False
    assert calls == []
    config.set("OPTION", "configured")
    assert config.peek("OPTION") == "configured"
    assert config.explain("OPTION")["resolved_value"] == "configured"
    assert calls == []
