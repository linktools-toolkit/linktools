#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""``ContainerManager``: the facade owning config, container discovery,
lifecycle, state, repos, and every other cntr subsystem."""
import json
import os
import pathlib
from typing import TYPE_CHECKING

from linktools import utils
from linktools.system import get_gid, get_lan_ip, get_machine, get_system, get_uid, get_user
from linktools.core import AliasProvider, ConfigField, LazyProvider, PromptProvider, ConfirmProvider
from linktools.decorator import cached_property
from linktools.errors import ConfigNotFoundError

from .container import BaseContainer, ContainerError, NoContainerInstalledError
from .ext import Integration
from .runtime.process import DEFAULT_DOCKER_HOST

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Iterator, Tuple, Mapping, Optional
    from linktools.core import CacheNamespace, ConfigStore, Environ
    from .registry.registry import ContainerResolver
    from .registry.loader import ContainerLoader, ContainerLoadError
    from ._operations import ComposeOperations
    from .runtime.compose import ComposeRunner
    from .runtime.process import RuntimeProcessFactory
    from .runtime.structured import StructuredCommandRunner
    from .runtime.inspect import DockerInspector
    from .runtime.images import ImagePreparer
    from .lifecycle.dispatcher import LifecycleDispatcher
    from .lifecycle.hooks import HookRegistry
    from .state.running import RunningStateStore
    from .state import InstalledStateStore
    from .repo.service import RepoService
    from .artifacts import ArtifactIndex
    from .execution.planner import ExecutionPlanner


class ContainerManager:

    def __init__(self, environ: "Environ", name: str = "aio"):  # all_in_one
        self.environ = environ
        self.name = name or environ.name
        self.logger = environ.get_logger("container")

        self.config = self.environ.build_config("container", "", profile_defaults=True)
        self._config_field_owners = {}
        for key, spec in self.fields.items():
            self.register_config_field("manager", ConfigField.coerce(key, spec))

        # Discovery errors are retained for diagnostics such as Doctor.
        self.container_load_errors: "list[ContainerLoadError]" = []

        self.docker_container_name = "container.py"
        self.docker_compose_names = ("compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml")

    @property
    def user(self) -> str:
        return get_user()

    @property
    def uid(self) -> int:
        return get_uid()

    @property
    def gid(self) -> int:
        return get_gid()

    @property
    def system(self) -> str:
        return get_system()

    @property
    def machine(self) -> str:
        return get_machine()

    @property
    def fields(self) -> "dict[str, Any]":
        return dict(
            CNTR_HOST=ConfigField.chain(
                PromptProvider(),
                LazyProvider(lambda r: get_lan_ip()),
            ),
            DOCKER_HOST=DEFAULT_DOCKER_HOST,

            COMPOSE_PROJECT_NAME=self.name,
            COMPOSE_RESTART="unless-stopped",
            COMPOSE_LOGGING=ConfigField(cast="json", default={"driver": "json-file", "options": {"max-size": "10m"}},
                                        validator=lambda value: isinstance(value, dict)),

            DOCKER_USER=ConfigField.chain(
                PromptProvider(cached=True),
                default=os.environ.get("SUDO_USER", self.user).replace(" ", ""),
            ),
            DOCKER_UID=ConfigField(provider=LazyProvider(
                lambda r: get_uid(r.get("DOCKER_USER", type=str)),
            )),
            DOCKER_GID=ConfigField(provider=LazyProvider(
                lambda r: get_gid(r.get("DOCKER_USER", type=str)),
            )),
            DOCKER_SUDO_ENABLED=ConfigField.chain(
                ConfirmProvider(cached=True), cast=bool, default=True,
            ) if self.system == "linux" and os.getuid() != 0 else ConfigField(cast=bool, default=True),

            DOCKER_APP_PATH=ConfigField.chain(
                PromptProvider(cached=True), cast="path", default=str(self.data_path.joinpath("app")),
            ),
            DOCKER_APP_DATA_PATH=ConfigField(cast="path", provider=AliasProvider("DOCKER_APP_PATH")),
            DOCKER_USER_DATA_PATH=ConfigField.chain(
                PromptProvider(cached=True), cast="path", default=str(self.data_path.joinpath("user_data")),
            ),
            DOCKER_DOWNLOAD_PATH=ConfigField.chain(
                PromptProvider(cached=True), cast="path", default=str(self.data_path.joinpath("download")),
            ),
        )

    @property
    def debug(self) -> bool:
        # Routed through config (cast=bool) instead of a raw
        # os.environ.get(...) -- DEBUG=0/DEBUG=false must parse as False,
        # not the truthy-any-non-empty-string behavior a bare os.environ
        # read (or Python's own bool(str)) would give.
        return self.config.get("DEBUG", type=bool, default=self.environ.debug)

    # Plain @property, not @cached_property -- these few config-derived
    # values are cheap to resolve (config.get() is itself memoized per
    # revision), and caching them here would let a set_config/persist/reload
    # within the same process keep returning a stale value forever, since
    # nothing ever invalidates a manager-level cached_property.
    @property
    def docker_sudo_enabled(self) -> bool:
        return self.config.get("DOCKER_SUDO_ENABLED", type=bool)

    @property
    def container_host(self) -> str:
        host = self.config.get("DOCKER_HOST", type=str)
        if host:
            left, sep, right = host.partition("://")
            return right or left
        return DEFAULT_DOCKER_HOST

    @property
    def host(self) -> str:
        return self.config.get("CNTR_HOST", type=str)

    @property
    def project_name(self) -> str:
        return self.config.get("COMPOSE_PROJECT_NAME")

    @cached_property
    def root_path(self) -> "Path":
        return pathlib.Path(os.path.dirname(__file__))

    @property
    def app_path(self) -> "Path":
        return self.config.get("DOCKER_APP_PATH")

    @property
    def app_data_path(self) -> "Path":
        return self.config.get("DOCKER_APP_DATA_PATH")

    @cached_property
    def data_path(self) -> "Path":
        return self.environ.get_data_path("container")

    @cached_property
    def temp_path(self) -> "Path":
        return self.environ.get_temp_path("container")

    @cached_property
    def settings(self) -> "ConfigStore":
        """Persistent store for all of cntr's own state: INSTALLED_CONTAINERS/
        INSTALLED_REPOS (top-level keys) plus each container's own operational
        settings (namespaced ``cntr:app:<name>`` keys, see BaseContainer.settings).
        """
        from ._migrate import migrate_legacy_settings

        return migrate_legacy_settings(
            self, 
            self.environ.build_config_store("container.json")
        )

    @cached_property
    def cache(self) -> "CacheNamespace":
        """Transient settings (RUNNING_CONTAINERS, ...) in the cache store."""
        return self.environ.cache.namespace("cntr")

    @cached_property
    def containers(self) -> "dict[str, BaseContainer]":
        containers = self.loader.containers
        self.lifecycle.initialize(containers.values())
        return containers

    @cached_property
    def hooks(self) -> "HookRegistry":
        from .lifecycle.hooks import HookRegistry
        return HookRegistry(owner=self, scope="manager")

    @cached_property
    def compose_runner(self) -> "ComposeRunner":
        # CLI and per-container exec route through this so both share one
        # docker-compose argument builder.
        from .runtime.compose import ComposeRunner
        return ComposeRunner(self)

    @cached_property
    def compose_operations(self) -> "ComposeOperations":
        # Root up/restart/down and the `compose` command both dispatch
        # through this so they can never drift from each other.
        from ._operations import ComposeOperations
        return ComposeOperations(self)

    @cached_property
    def resolver(self) -> "ContainerResolver":
        from .registry.registry import ContainerResolver
        return ContainerResolver(self)

    @cached_property
    def loader(self) -> "ContainerLoader":
        from .registry.loader import ContainerLoader
        return ContainerLoader(self)

    @cached_property
    def runtime(self) -> "RuntimeProcessFactory":
        from .runtime.process import RuntimeProcessFactory
        return RuntimeProcessFactory(self)

    @cached_property
    def structured_runner(self) -> "StructuredCommandRunner":
        from .runtime.structured import StructuredCommandRunner
        return StructuredCommandRunner(self)

    @cached_property
    def docker_inspector(self) -> "DockerInspector":
        from .runtime.inspect import DockerInspector
        return DockerInspector(self)

    @cached_property
    def image_preparer(self) -> "ImagePreparer":
        from .runtime.images import ImagePreparer
        return ImagePreparer(self)

    @cached_property
    def artifact_index(self) -> "ArtifactIndex":
        from .artifacts import ArtifactIndex
        return ArtifactIndex(self)

    @cached_property
    def planner(self) -> "ExecutionPlanner":
        from .execution.planner import ExecutionPlanner
        return ExecutionPlanner(self)

    @cached_property
    def lifecycle(self) -> "LifecycleDispatcher":
        from .lifecycle.dispatcher import LifecycleDispatcher
        return LifecycleDispatcher(self)

    @cached_property
    def running_state(self) -> "RunningStateStore":
        from .state.running import RunningStateStore
        return RunningStateStore(self)

    @cached_property
    def installed_state(self) -> "InstalledStateStore":
        from .state import InstalledStateStore
        return InstalledStateStore(self)

    @cached_property
    def repos(self) -> "RepoService":
        from .repo.service import RepoService
        return RepoService(self)

    @cached_property
    def integration_snapshot(self) -> "Mapping[str, Tuple[Integration, ...]]":
        """Freeze declaration structure once without resolving its lazy values."""
        from types import MappingProxyType

        result = {}
        for producer in self.installed_state.get(resolve=True):
            try:
                declarations = tuple(Integration.iter_declarations(producer.integrations))
            except ValueError as error:
                raise ContainerError("%s in %s" % (error, producer.name)) from error
            for declaration in declarations:
                name = declaration.consumer
                if not isinstance(name, str) or name not in self.containers:
                    raise ContainerError("Unknown integration consumer %r in %s" % (name, producer.name))
            result[producer.name] = tuple(declarations)
        return MappingProxyType(result)

    def iter_integrations(self, consumer_name: str) -> "Iterator[Tuple[BaseContainer, Integration]]":
        """Yield read-only declaration inputs from the command's installed snapshot."""
        if consumer_name not in self.containers:
            raise ContainerError("Unknown integration consumer: " + consumer_name)
        snapshot = self.integration_snapshot
        if consumer_name not in snapshot:
            return
        for producer_name, declarations in snapshot.items():
            for declaration in declarations:
                if declaration.consumer == consumer_name:
                    yield self.containers[producer_name], declaration

    def register_config_field(self, owner: str, field: ConfigField) -> None:
        previous_owner = self._config_field_owners.get(field.name)
        if previous_owner is not None:
            previous = self.config.schema.get(field.name)
            if vars(previous) == vars(field):
                return
            if previous_owner != owner:
                raise ContainerError("Conflicting config field %s declared by %s and %s" %
                                     (field.name, previous_owner, owner))
        self.config.define(field)
        self._config_field_owners[field.name] = owner

    def load_installed_config_metadata(self) -> "list[BaseContainer]":
        """Load installed containers and register their own config fields,
        without preparing operation inputs or touching
        ``docker_file``/``docker_compose``.

        Safe for anything that only needs config metadata: config
        set/get/list/explain/validate/reload, Root ``list``, Plan, Doctor.
        Returns ``[]`` when nothing is installed instead of raising -- see
        ``prepare_installed_containers`` for the variant that rejects an empty installed project.
        """
        all_containers = self.containers
        containers = self.installed_state.get(resolve=True)
        for container in all_containers.values():
            container.enable = container in containers
        for container in reversed(containers):
            container.register_fields()
        return containers

    def load_operation_config_metadata(self) -> "list[BaseContainer]":
        """Load metadata and require migrated settings for installed components."""
        from ._migrate import CONFIG_CHANGED_KEYS

        containers = self.load_installed_config_metadata()
        owners = {"manager", *("container:" + container.name for container in containers)}
        persisted = set(self.config.persisted_keys())
        legacy = []
        for key, canonical in CONFIG_CHANGED_KEYS.items():
            if self._config_field_owners.get(canonical) not in owners:
                continue
            # HOST can be an unrelated ambient variable.
            if key == "HOST" and key not in persisted:
                continue
            try:
                self.config.peek(key)
            except ConfigNotFoundError:
                continue
            legacy.append(key)
        if legacy:
            raise ContainerError(
                "Renamed configuration keys: %s. Run ct-cntr config migrate for persisted keys "
                "and update environment/profile keys." % ", ".join(legacy))

        if self._config_field_owners.get("NGINX_INDEX_URL") in owners:
            for key in ("NGINX_DEFAULT_SCHEME", "NGINX_DEFAULT_PORT"):
                try:
                    self.config.peek(key)
                except ConfigNotFoundError:
                    continue
                raise ContainerError(
                    "%s is no longer an independent setting; configure NGINX_INDEX_URL if needed "
                    "and remove the old key." % key)
        return containers

    def prepare_installed_containers(self) -> "list[BaseContainer]":
        """Load config metadata and prepare all installed execution inputs."""
        containers = self.load_operation_config_metadata()
        if not containers:
            raise NoContainerInstalledError("No container installed")
        self.lifecycle.prepare(containers)
        return containers
