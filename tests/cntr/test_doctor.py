#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only doctor checks.

scan_compose is a pure function over a rendered compose dict; Doctor.run ties the
checks together and must never modify the config store.
"""
from typing import TYPE_CHECKING

from linktools.cntr.doctor import (
    ARTIFACT_STALE, COMPOSE_VALIDATION_FAILED, SECURITY_DOCKER_SOCKET_MOUNT, SECURITY_LATEST_IMAGE,
    SECURITY_TLS_DISABLED, Doctor, Finding, WARN, scan_compose,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any
    import pytest


def _messages(findings):
    return [f.message for f in findings]


def test_scan_reports_latest_tag():
    assert any("latest" in m for m in _messages(scan_compose("c", {"services": {"a": {"image": "x:latest"}}})))


def test_scan_reports_untagged_image_as_latest():
    assert any("latest" in m for m in _messages(scan_compose("c", {"services": {"a": {"image": "nginx"}}})))


def test_scan_ignores_pinned_tag():
    assert not any("latest" in m for m in _messages(scan_compose("c", {"services": {"a": {"image": "nginx:1.25"}}})))


def test_scan_keeps_registry_port_out_of_tag():
    # registry.example:5000/x:1.2 -> tag is 1.2, not "5000/x".
    assert not any("latest" in m for m in _messages(
        scan_compose("c", {"services": {"a": {"image": "registry.example:5000/x:1.2"}}})))


def test_scan_reports_docker_socket_mount():
    msgs = _messages(scan_compose("c", {"services": {"a": {
        "image": "x:1", "volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}}}))
    assert any("docker socket" in m for m in msgs)


def test_scan_reports_tls_disabled_list_env():
    msgs = _messages(scan_compose("c", {"services": {"a": {
        "image": "x:1", "environment": ["NODE_TLS_REJECT_UNAUTHORIZED=0"]}}}))
    assert any("NODE_TLS_REJECT_UNAUTHORIZED" in m for m in msgs)


def test_scan_reports_tls_disabled_dict_env():
    msgs = _messages(scan_compose("c", {"services": {"a": {
        "image": "x:1", "environment": {"NODE_TLS_REJECT_UNAUTHORIZED": "0"}}}}))
    assert any("NODE_TLS_REJECT_UNAUTHORIZED" in m for m in msgs)


def test_scan_clean_compose_has_no_warnings():
    findings = [f for f in scan_compose("c", {"services": {"a": {
        "image": "x:1.2", "volumes": ["/data:/data"]}}}) if f.severity == WARN]
    assert findings == []


def test_lock_is_fully_removed(fresh_manager):
    """Deployment Lock (and its Doctor finding) is gone with no trace: no
    manager.lock_store, no Doctor.check_lock, no lock.* finding code."""
    assert not hasattr(fresh_manager, "lock_store")
    assert not hasattr(Doctor, "check_lock")
    findings = Doctor(fresh_manager).run()
    assert not any((f.code or "").startswith("lock.") for f in findings)


def test_doctor_runs_on_builtins(fresh_manager):
    findings = Doctor(fresh_manager).run()
    assert isinstance(findings, list)
    assert all(isinstance(f, Finding) for f in findings)
    assert findings  # at least the runtime finding


def test_doctor_does_not_write_to_config_store(fresh_manager, monkeypatch):
    store = fresh_manager.environ._config_store
    writes = []
    original_set = store.set

    def spy(*args, **kwargs):
        writes.append(args)
        return original_set(*args, **kwargs)

    monkeypatch.setattr(store, "set", spy)
    Doctor(fresh_manager).run()
    assert writes == [], f"doctor wrote to config store: {writes}"


def test_doctor_cli_does_not_resolve_new_cached_values(
        tmp_path: "Path", monkeypatch: "pytest.MonkeyPatch", capsys: "pytest.CaptureFixture[str]") -> None:
    import json
    import linktools.rich as rich
    from linktools.cntr import BaseContainer
    from linktools.cntr.commands import _shared
    from linktools.cntr.commands.root import Command
    from linktools.core import Config, ConfigField, LazyProvider, PromptProvider
    from test_loader_structured_errors import _fresh_standalone_manager

    manager = _fresh_standalone_manager(tmp_path)
    calls = []

    def prompt(*args: "Any", **kwargs: "Any") -> None:
        calls.append("prompt")
        raise AssertionError("doctor must not prompt")

    monkeypatch.setattr(rich, "prompt", prompt)
    monkeypatch.setattr("linktools.cntr.doctor.shutil.which", lambda name: None)
    roots = [tmp_path / "prompted", tmp_path / "generated"]
    providers = [PromptProvider(default="example:1", cached=True),
                 LazyProvider(lambda config: calls.append("generate") or "example:1", cached=True)]
    containers = []
    for root, provider in zip(roots, providers):
        root.mkdir()
        key = root.name.upper() + "_IMAGE"
        (root / "compose.yml").write_text('services:\n  app:\n    image: "{{ ' + key + ' }}"\n')
        container = BaseContainer(manager, root, name=root.name)
        manager.config.define(ConfigField(key, provider=provider))
        containers.append(container)
    monkeypatch.setattr(manager, "containers", {container.name: container for container in containers})
    manager.settings.set("INSTALLED_CONTAINERS", [container.name for container in containers])
    manager.config.persist("DOCKER_SUDO_ENABLED", True)
    manager.config.persist("EXISTING", "unchanged")
    monkeypatch.setattr(_shared, "manager", manager)
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for path in manager.environ.paths.config.glob("*.json")}
    persisted = manager.config.persisted_keys()

    assert Command()(["doctor", "--json", "--check"]) != 0

    payload = json.loads(capsys.readouterr().out)
    unavailable = [finding for finding in payload["findings"]
                   if finding["code"] == COMPOSE_VALIDATION_FAILED]
    assert {finding["component"] for finding in unavailable} == {root.name for root in roots}
    assert all("read-only" in finding["message"] for finding in unavailable)
    assert calls == []
    assert manager.config.persisted_keys() == persisted
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in manager.environ.paths.config.glob("*.json")} == before
    assert not Config.is_read_only_resolution()


def test_doctor_reports_unconfigured_runtime_without_skipping_other_checks(
        tmp_path: "Path", monkeypatch: "pytest.MonkeyPatch") -> None:
    from linktools.core import Config, ConfigField, PromptProvider
    from test_loader_structured_errors import _fresh_standalone_manager

    manager = _fresh_standalone_manager(tmp_path)
    manager.config.define(ConfigField("DOCKER_SUDO_ENABLED", provider=PromptProvider(cached=True)))
    monkeypatch.setattr("linktools.cntr.doctor.shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(manager, "containers", {})
    monkeypatch.setattr(manager.repos, "get_all", lambda: {})
    doctor = Doctor(manager)
    later = Finding(WARN, "independent finding")
    monkeypatch.setattr(doctor, "check_artifacts", lambda containers: [later])

    findings = doctor.run()

    assert any(finding.severity == WARN and "read-only" in finding.message for finding in findings)
    assert later in findings
    assert manager.config.persisted_keys() == []
    assert not Config.is_read_only_resolution()


def test_doctor_json_does_not_create_project_value_after_checks(
        tmp_path: "Path", monkeypatch: "pytest.MonkeyPatch", capsys: "pytest.CaptureFixture[str]") -> None:
    import json
    from linktools.cntr.commands import _shared
    from linktools.cntr.commands.root import Command
    from linktools.core import Config, ConfigField, LazyProvider
    from test_loader_structured_errors import _fresh_standalone_manager

    manager = _fresh_standalone_manager(tmp_path)
    calls = []
    manager.config.define(ConfigField("COMPOSE_PROJECT_NAME", provider=LazyProvider(
        lambda config: calls.append("project") or "generated-project", cached=True)))
    manager.config.persist("DOCKER_SUDO_ENABLED", True)
    manager.settings.set("INSTALLED_CONTAINERS", [])
    monkeypatch.setattr(manager, "containers", {})
    monkeypatch.setattr(_shared, "manager", manager)
    monkeypatch.setattr("linktools.cntr.doctor.shutil.which", lambda name: None)
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for path in manager.environ.paths.config.glob("*.json")}

    assert Command()(["doctor", "--json", "--check"]) != 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["project"] is None
    assert any(finding["severity"] == WARN and finding["component"] == "project" and
               "read-only" in finding["message"] for finding in payload["findings"])
    assert calls == []
    assert manager.config.persisted_keys() == ["DOCKER_SUDO_ENABLED"]
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in manager.environ.paths.config.glob("*.json")} == before
    assert not Config.is_read_only_resolution()


# -- Finding stable codes --------------------------------------------------

def test_finding_is_frozen_with_code_component_details_defaults():
    finding = Finding(WARN, "message")
    assert finding.code is None
    assert finding.component is None
    assert finding.details == {}
    import pytest as _pytest
    with _pytest.raises(Exception):
        finding.severity = "OK"


def test_scan_compose_findings_carry_stable_codes():
    latest = scan_compose("c", {"services": {"a": {"image": "nginx"}}})
    assert any(f.code == SECURITY_LATEST_IMAGE for f in latest)

    socket_mount = scan_compose("c", {"services": {"a": {
        "image": "x:1", "volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}}})
    assert any(f.code == SECURITY_DOCKER_SOCKET_MOUNT for f in socket_mount)

    tls = scan_compose("c", {"services": {"a": {
        "image": "x:1", "environment": ["NODE_TLS_REJECT_UNAUTHORIZED=0"]}}})
    assert any(f.code == SECURITY_TLS_DISABLED for f in tls)


# -- Artifact staleness (report-only) --------------------------------------

def test_check_artifacts_is_empty_when_index_is_empty(fresh_manager):
    assert Doctor(fresh_manager).check_artifacts(fresh_manager.containers.values()) == []


def test_check_artifacts_reports_stale_entry_not_deletes_it(fresh_manager):
    from _harness import configure_builtin_inputs
    configure_builtin_inputs(fresh_manager)
    fresh_manager.artifact_index.record({
        "compose/ghost.yml": dict(kind="compose", container="ghost", sha256="abc", source=None),
    })
    findings = Doctor(fresh_manager).check_artifacts(fresh_manager.containers.values())
    assert any(f.code == ARTIFACT_STALE and "ghost" in f.message for f in findings)
    # Report-only: the index entry itself must still be present afterward.
    assert "compose/ghost.yml" in fresh_manager.artifact_index.load()


# -- CLI: --json / --check / --runtime ---------------------------------------

def test_doctor_json_output_is_stable_schema(fresh_manager, capsys, monkeypatch):
    import json
    import linktools.cntr.__main__ as cntr_main
    import linktools.cntr.commands._shared as cntr_shared
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)

    cntr_main.command.on_command_doctor(as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["project"] == fresh_manager.project_name
    assert isinstance(payload["findings"], list)
    for entry in payload["findings"]:
        assert set(entry.keys()) == {"severity", "code", "component", "message", "details"}


def test_doctor_default_command_does_not_raise_regardless_of_findings(fresh_manager, monkeypatch):
    import linktools.cntr.__main__ as cntr_main
    import linktools.cntr.commands._shared as cntr_shared
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    # Must not raise even though this sandbox has no docker binary (WARN findings).
    cntr_main.command.on_command_doctor()


# -- Compose config validation (--runtime only) -------------------------------

def test_check_compose_validation_is_empty_without_docker_binary(fresh_manager, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr(fresh_manager.docker_inspector, "validate_compose",
                        lambda containers: pytest.fail("Missing Docker must skip native validation"))
    findings = Doctor(fresh_manager).check_compose_validation(fresh_manager.containers.values())
    assert findings == []


def test_check_compose_validation_reports_failure_when_docker_present(fresh_manager, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)

    class _FailedResult:
        succeeded = False
        stderr = "service \"nginx\" refers to undefined network"

    monkeypatch.setattr(
        fresh_manager.docker_inspector, "validate_compose",
        lambda containers: _FailedResult(),
    )
    findings = Doctor(fresh_manager).check_compose_validation(fresh_manager.containers.values())
    assert any(f.code == COMPOSE_VALIDATION_FAILED for f in findings)


def test_check_compose_validation_is_empty_when_it_succeeds(fresh_manager, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)

    class _OkResult:
        succeeded = True
        stderr = ""

    monkeypatch.setattr(
        fresh_manager.docker_inspector, "validate_compose",
        lambda containers: _OkResult(),
    )
    findings = Doctor(fresh_manager).check_compose_validation(fresh_manager.containers.values())
    assert findings == []


def _stub_runtime_probes_and_docker_present(fresh_manager, monkeypatch):
    """Make check_runtime() see a `docker` binary without spawning a real
    subprocess for the engine/compose version probes."""
    from linktools.cntr.runtime.inspect import DockerEngineVersion
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(fresh_manager.docker_inspector, "get_engine_version",
                        lambda: DockerEngineVersion(client="1.0", server="1.0", api="1.0"))
    monkeypatch.setattr(fresh_manager.docker_inspector, "get_compose_version", lambda: "2.0")


def test_doctor_run_with_runtime_true_includes_compose_validation(fresh_manager, monkeypatch):
    _stub_runtime_probes_and_docker_present(fresh_manager, monkeypatch)

    class _FailedResult:
        succeeded = False
        stderr = "boom"

    monkeypatch.setattr(
        fresh_manager.docker_inspector, "validate_compose",
        lambda containers: _FailedResult(),
    )
    findings = Doctor(fresh_manager).run(runtime=True)
    assert any(f.code == COMPOSE_VALIDATION_FAILED for f in findings)


def test_doctor_run_with_runtime_false_skips_compose_validation(fresh_manager, monkeypatch):
    _stub_runtime_probes_and_docker_present(fresh_manager, monkeypatch)
    called = []

    def fake_validate(containers):
        called.append(1)
        raise AssertionError("must not be called when runtime=False")

    monkeypatch.setattr(fresh_manager.docker_inspector, "validate_compose", fake_validate)
    Doctor(fresh_manager).run(runtime=False)
    assert called == []


# -- Repo .linktools.json requirement/validity reporting --------------------

def test_check_repos_reports_unsatisfied_requirement_as_warn(fresh_manager, tmp_path, monkeypatch):
    """An unsatisfied `requires.linktools-cntr` now fails closed, so
    repos.add() itself would reject this repo -- inject it directly
    into the repo store (simulating a repo that became incompatible after
    being installed) to exercise Doctor's reporting."""
    import json as json_module
    repo_dir = tmp_path / "repo_src"
    repo_dir.mkdir()
    (repo_dir / ".linktools.json").write_text(json_module.dumps({
        "requires": {"linktools-cntr": ">=999.0"},
    }), encoding="utf-8")
    (repo_dir / "container.py").write_text(
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n    pass\n",
        encoding="utf-8",
    )
    repos = dict(fresh_manager.repos.get_all())
    repos[str(repo_dir)] = dict(type="local", repo_path=str(repo_dir), repo_name="repo_src")
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: repos)

    findings = Doctor(fresh_manager).check_repos()
    assert any(
        f.severity == WARN and f.code == "repo.incompatible" and "linktools-cntr" in f.message
        for f in findings
    )


def test_doctor_reports_invalid_local_config(fresh_manager, tmp_path, monkeypatch):
    """A `.linktools.json` whose `requires` fails shape validation (here: a
    non-object `requires`) is reported, not silently treated as having
    nothing to check. ``ProjectProfile`` itself does no shape validation at
    load time -- ``ensure_requirement`` is what rejects it, so this surfaces
    as an incompatibility finding rather than a load-error finding."""
    import json as json_module
    repo_dir = tmp_path / "repo_src"
    repo_dir.mkdir()
    (repo_dir / ".linktools.json").write_text(json_module.dumps({
        "requires": "not-an-object",
    }), encoding="utf-8")
    (repo_dir / "container.py").write_text(
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n    pass\n",
        encoding="utf-8",
    )
    repos = dict(fresh_manager.repos.get_all())
    repos[str(repo_dir)] = dict(type="local", repo_path=str(repo_dir), repo_name="repo_src")
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: repos)

    findings = Doctor(fresh_manager).check_repos()
    assert any(f.code == "repo.incompatible" and str(repo_dir) in (f.component or "") for f in findings)


def test_doctor_reports_invalid_requirement_specifier(fresh_manager, tmp_path, monkeypatch):
    import json as json_module
    repo_dir = tmp_path / "repo_src"
    repo_dir.mkdir()
    (repo_dir / ".linktools.json").write_text(json_module.dumps({
        "requires": {"linktools-cntr": "not a valid specifier!!"},
    }), encoding="utf-8")
    (repo_dir / "container.py").write_text(
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n    pass\n",
        encoding="utf-8",
    )
    repos = dict(fresh_manager.repos.get_all())
    repos[str(repo_dir)] = dict(type="local", repo_path=str(repo_dir), repo_name="repo_src")
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: repos)

    findings = Doctor(fresh_manager).check_repos()
    assert any(f.code == "repo.incompatible" and str(repo_dir) in (f.component or "") for f in findings)


def test_doctor_and_loader_use_same_requirement_gate(fresh_manager, tmp_path, monkeypatch):
    """Whatever ContainerLoader/RepoStore.add reject as incompatible at
    load-time, Doctor must also flag on an already-installed repo -- proving
    they share one gate instead of silently disagreeing."""
    import json as json_module
    from linktools.cntr.container import ContainerError
    import pytest as _pytest

    data = {"requires": {"linktools-cntr": ">=999.0"}}
    repo_dir = tmp_path / "repo_src"
    repo_dir.mkdir()
    (repo_dir / ".linktools.json").write_text(json_module.dumps(data), encoding="utf-8")
    (repo_dir / "container.py").write_text(
        "from linktools.cntr.container import BaseContainer\n\n\n"
        "class Container(BaseContainer):\n    pass\n",
        encoding="utf-8",
    )

    with _pytest.raises(ContainerError):
        fresh_manager.repos.add(str(repo_dir), replace=True)

    # Simulate the repo having been installed anyway (e.g. pre-existing
    # before this gate existed) to exercise Doctor's independent path.
    repos = dict(fresh_manager.repos.get_all())
    repos[str(repo_dir)] = dict(type="local", repo_path=str(repo_dir), repo_name="repo_src")
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: repos)

    findings = Doctor(fresh_manager).check_repos()
    assert any(f.code == "repo.incompatible" for f in findings)


def test_doctor_check_raises_when_warn_finding_present(fresh_manager, monkeypatch):
    import linktools.cntr.__main__ as cntr_main
    import linktools.cntr.commands._shared as cntr_shared
    from linktools.cntr.container import ContainerError
    monkeypatch.setattr(cntr_shared, "manager", fresh_manager)
    # No docker binary in this sandbox -> at least one WARN finding.
    import pytest as _pytest
    with _pytest.raises(ContainerError):
        cntr_main.command.on_command_doctor(check=True)


def test_doctor_uses_repository_facts_and_continues_after_bad_roots(fresh_manager, tmp_path, monkeypatch):
    import json
    from linktools.cntr.repo.service import RepoService

    local = tmp_path / "local"
    local.mkdir()
    (local / "container.py").write_text("raise AssertionError('must not execute')")
    (local / ".linktools.json").write_text(json.dumps({"requires": "not-an-object"}))
    missing = tmp_path / "missing"
    dangling = tmp_path / "dangling"
    dangling.symlink_to(missing)
    repos = {
        "missing": dict(type="git", repo_path=str(missing)),
        "dangling": dict(type="local", repo_path=str(dangling)),
        "bad-type": dict(type="unknown", repo_path=str(local)),
        "local": dict(type="local", repo_path=str(local)),
    }
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: repos)
    calls = []

    def describe(url, meta):
        calls.append(url)
        return RepoService.describe(fresh_manager.repos, url, meta)

    def unexpected_git(*args):
        raise AssertionError("local or unusable repositories must not use Git")

    monkeypatch.setattr(fresh_manager.repos, "describe", describe)
    monkeypatch.setattr(fresh_manager.repos.git, "inspect", unexpected_git)
    findings = Doctor(fresh_manager).check_repos()
    assert calls == list(repos)
    assert {(f.component, f.code) for f in findings if f.severity == WARN} == {
        ("missing", "repo.config_invalid"),
        ("dangling", "repo.config_invalid"),
        ("bad-type", "repo.config_invalid"),
        ("local", "repo.incompatible"),
    }
    assert any(f.component == "local" and "local repository" in f.message for f in findings)


def test_doctor_inspects_git_symlink_by_stored_type(fresh_manager, tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    link = tmp_path / "link"
    link.symlink_to(checkout, target_is_directory=True)
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: {
        "git": dict(type="git", repo_path=str(link)),
    })
    inspected = []

    def inspect(path):
        inspected.append(path)
        return dict(dirty=True)

    monkeypatch.setattr(fresh_manager.repos.git, "inspect", inspect)
    findings = Doctor(fresh_manager).check_repos()
    assert inspected == [str(link)]
    assert any(f.code == "repo.dirty" for f in findings)


def test_doctor_repository_inspection_failure_is_isolated(fresh_manager, monkeypatch):
    monkeypatch.setattr(fresh_manager.repos, "get_all", lambda: {"bad": {}, "good": {}})

    def describe(url, meta):
        if url == "bad":
            raise OSError("cannot inspect")
        return dict(compatibility_issues=[], available=True, repo_type="git", git=dict(dirty=True))

    monkeypatch.setattr(fresh_manager.repos, "describe", describe)
    findings = Doctor(fresh_manager).check_repos()
    assert [(f.component, f.code) for f in findings] == [
        ("bad", "repo.config_invalid"), ("good", "repo.dirty"),
    ]


def test_tree_provenance_is_not_reported_as_a_stale_file(fresh_manager):
    from _harness import configure_builtin_inputs
    configure_builtin_inputs(fresh_manager)
    fresh_manager.artifact_index.record({
        "app/empty": {"kind": "generated-config-tree", "container": "nginx",
                      "tree": "app/empty", "producers": []},
    })
    findings = Doctor(fresh_manager).check_artifacts(fresh_manager.containers.values())
    assert not any(f.code == ARTIFACT_STALE and "app/empty" in f.message for f in findings)
    assert "app/empty" in fresh_manager.artifact_index.load()
