#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.core import ExecutionContext
"""Runtime body and cleanup error precedence coverage."""
from ._runtime_test_helpers import model_features
from linktools.ai.model import create_model_binding

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.errors import AIError, ErrorCode

from linktools.ai.history import History
from linktools.ai.core import PromptLimits
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.persistence import Persistence
from linktools.ai.runtime import Runtime
from linktools.ai.workspace import Workspace


@pytest.fixture
def state_owners(monkeypatch: pytest.MonkeyPatch) -> list[Persistence]:
    owners: list[Persistence] = []
    initialize = Persistence.initialize

    async def capture(owner: Persistence, **kwargs: object) -> None:
        owners.append(owner)
        await initialize(owner, **kwargs)

    monkeypatch.setattr(Persistence, "initialize", capture)
    return owners


class _Components:
    handoff_callback = None
    state = None
    run_store = None
    metric_control = None
    catalog = object()
    compiler = object()
    execution = object()
    session = object()
    graph = object()
    evaluation = SimpleNamespace(_bind_observation=lambda *args: None)
    approval = object()
    external = object()
    event = object()
    artifact = object()
    task_node_runtime = None
    task_admissions = None
    budgets = None
    tree_streamer = None
    binding_resolver = None
    input_captures = None
    history = None
    memory_scope = None
    native_turn_read = None
    turn_runner = None
    require_session_available = None
    asset_sources = {}

    def __init__(self, close_callback) -> None:
        self.close_callback = close_callback


class _CaptureLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, message: str, *args: object) -> None:
        self.errors.append(message % args)

    def info(self, _message: str, *_args: object) -> None:
        return None


async def _compose(**_kwargs: object) -> _Components:
    async def close() -> None:
        raise AIError(
            ErrorCode.STORAGE_RECOVERY_REQUIRED,
            "cleanup secret should not replace body",
            safe_details={},
        )

    _kwargs["lifecycle"].close = close
    return _Components(close)


async def _compose_with_successful_close(
    **_kwargs: object,
) -> _Components:
    async def close() -> None:
        return None

    return _Components(close)


def _workspace(tmp_path: Path) -> Workspace:
    return Workspace.load(tmp_path)


@pytest.mark.asyncio
async def test_runtime_body_error_wins_over_cleanup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    monkeypatch.setattr(factory, "compose_runtime_components", _compose)
    with pytest.raises(ValueError, match="body secret"):
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            raise ValueError("body secret")


@pytest.mark.asyncio
async def test_runtime_body_error_wins_when_close_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    monkeypatch.setattr(
        factory,
        "compose_runtime_components",
        _compose_with_successful_close,
    )
    with pytest.raises(ValueError, match="body secret"):
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            raise ValueError("body secret")


@pytest.mark.asyncio
async def test_runtime_close_error_still_propagates_after_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    monkeypatch.setattr(factory, "compose_runtime_components", _compose)
    with pytest.raises(AIError) as raised:
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            pass
    assert raised.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED


@pytest.mark.asyncio
async def test_runtime_construction_error_wins_when_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory
    import linktools.ai.runtime._runtime_service as runtime_service

    def fail_runtime(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("construction secret")

    monkeypatch.setattr(factory, "compose_runtime_components", _compose)
    monkeypatch.setattr(Runtime, "_bind_agent_components", fail_runtime)
    with pytest.raises(RuntimeError, match="construction secret"):
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            pass


@pytest.mark.asyncio
async def test_runtime_cancellation_wins_when_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    monkeypatch.setattr(factory, "compose_runtime_components", _compose)
    with pytest.raises(asyncio.CancelledError):
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_secondary_cleanup_log_excludes_business_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory
    import linktools.ai.runtime._runtime_service as runtime_service

    logger = _CaptureLogger()
    monkeypatch.setattr(factory, "compose_runtime_components", _compose)
    monkeypatch.setattr(runtime_service, "_logger", logger)
    with pytest.raises(ValueError, match="body secret"):
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()) as persistence, Runtime.open(
            persistence=persistence,
            context=ExecutionContext(None),
            features=model_features(create_model_binding(api='openai', model="test-model"), RuntimeFeatures("lifecycle", limits=PromptLimits())),
        ):
            raise ValueError("body secret")

    assert logger.errors
    rendered = "\n".join(logger.errors)
    assert "runtime.body" in rendered
    assert "body secret" not in rendered
    assert "cleanup secret" not in rendered


@pytest.mark.asyncio
async def test_runtime_history_body_error_wins_over_state_close_error(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    original_close = Persistence.close

    async def close_with_failure(_state: Persistence) -> None:
        raise RuntimeError("history cleanup secret")

    monkeypatch.setattr(Persistence, "close", close_with_failure)
    try:
        with pytest.raises(ValueError, match="history body secret"):
            async with Persistence.open('lifecycle', storage=state, tenant_id="default", read_only=True) as history_persistence_240, History.open(persistence=history_persistence_240):
                raise ValueError("history body secret")
    finally:
        await original_close(state_owners[0])


@pytest.mark.asyncio
async def test_runtime_history_body_error_wins_when_close_succeeds(
    state_owners: list[Persistence],
    tmp_path: Path,
) -> None:
    state = PersistenceStorage.in_memory()

    with pytest.raises(ValueError, match="history body secret"):
        async with Persistence.open('lifecycle', storage=state, tenant_id="default", read_only=True) as history_persistence_254, History.open(persistence=history_persistence_254):
            raise ValueError("history body secret")

    assert state_owners[0].ready is False


@pytest.mark.asyncio
async def test_runtime_history_close_error_still_propagates_after_success(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    original_close = Persistence.close

    async def close_with_failure(_state: Persistence) -> None:
        raise RuntimeError("history cleanup")

    monkeypatch.setattr(Persistence, "close", close_with_failure)
    try:
        with pytest.raises(RuntimeError, match="history cleanup"):
            async with Persistence.open('lifecycle', storage=state, tenant_id="default", read_only=True) as history_persistence_275, History.open(persistence=history_persistence_275):
                pass
    finally:
        await original_close(state_owners[0])


@pytest.mark.asyncio
async def test_runtime_history_cancellation_wins_when_close_fails(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    original_close = Persistence.close

    async def close_with_failure(_state: Persistence) -> None:
        raise RuntimeError("history cleanup")

    monkeypatch.setattr(Persistence, "close", close_with_failure)
    try:
        with pytest.raises(asyncio.CancelledError):
            async with Persistence.open('lifecycle', storage=state, tenant_id="default", read_only=True) as history_persistence_296, History.open(persistence=history_persistence_296):
                raise asyncio.CancelledError
    finally:
        await original_close(state_owners[0])


@pytest.mark.asyncio
async def test_failed_composition_releases_resources_before_persistence_close(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    state = PersistenceStorage.in_memory()
    close_calls = 0
    original_close = Persistence.close

    async def count_close(current: Persistence) -> None:
        nonlocal close_calls
        close_calls += 1
        await original_close(current)

    def fail_history_reader(
        _namespace: str,
        _state: Persistence,
        _grant_key: bytes,
        _run_store: object,
    ) -> None:
        raise RuntimeError("history reader construction failed")

    monkeypatch.setattr(Persistence, "close", count_close)
    monkeypatch.setattr(factory, "_execution_history_reader", fail_history_reader)
    with pytest.raises(RuntimeError, match="history reader construction failed"):
        async with Persistence.open("lifecycle", storage=state) as persistence:
            await factory.compose_runtime_components(
                persistence=persistence,
                features=model_features(create_model_binding(api='openai', model="test-model")),
            )
    assert state_owners[0].ready is False
    assert close_calls == 1


@pytest.mark.asyncio
async def test_compose_build_cleanup_preserves_construction_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    state = PersistenceStorage.in_memory()

    class FailingExecutionService:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("build secret")

    async def fail_close(_state: Persistence) -> None:
        raise RuntimeError("cleanup secret")

    monkeypatch.setattr(factory, "DefaultExecutionService", FailingExecutionService)
    monkeypatch.setattr(Persistence, "close", fail_close)
    with pytest.raises(RuntimeError, match="build secret"):
        async with Persistence.open("lifecycle", storage=state) as persistence:
            await factory.compose_runtime_components(
                persistence=persistence,
                features=model_features(create_model_binding(api='openai', model="test-model")),
            )


@pytest.mark.asyncio
async def test_failed_build_leaves_persistence_cleanup_with_owner(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    state = PersistenceStorage.in_memory()
    close_calls = 0
    original_close = Persistence.close

    async def count_close(current: Persistence) -> None:
        nonlocal close_calls
        close_calls += 1
        await original_close(current)

    class FailingExecutionService:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("build failed")

    monkeypatch.setattr(Persistence, "close", count_close)
    monkeypatch.setattr(factory, "DefaultExecutionService", FailingExecutionService)
    async with Persistence.open("lifecycle", storage=state) as persistence:
        with pytest.raises(RuntimeError, match="build failed"):
            await factory.compose_runtime_components(
                persistence=persistence,
                features=model_features(create_model_binding(api='openai', model="test-model")),
            )
        assert persistence.ready is True
        assert close_calls == 0
    assert close_calls == 1
    assert state_owners[0].ready is False


@pytest.mark.asyncio
@pytest.mark.parametrize("resource_name", ("input", "workspace_access"))
async def test_partial_compose_cleanup_retains_failed_resource_for_retry(
    resource_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    class _CloseCounter:
        def __init__(self, *, fails: bool = False) -> None:
            self.calls = 0
            self._fails = fails

        async def preflight_close(self) -> None:
            return None

        async def close(self) -> None:
            self.calls += 1
            if self._fails:
                raise RuntimeError("cleanup failure")

    failing = _CloseCounter(fails=True)
    state = _CloseCounter()
    lifecycle = factory._AgentLifecycle()
    lifecycle.run_store = state
    if resource_name == "input":
        lifecycle.input_materializer = failing
    else:
        lifecycle.workspace_access = failing
    with pytest.raises(RuntimeError, match="cleanup failure"):
        await lifecycle.close()

    assert failing.calls == 1
    assert state.calls == 0
    failing._fails = False
    await lifecycle.close()
    assert failing.calls == 2
    assert state.calls == 1


@pytest.mark.asyncio
async def test_build_abort_continues_after_input_cleanup_failure(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import linktools.ai.runtime._factory as factory

    state = PersistenceStorage.in_memory()
    state_close_calls = 0
    original_state_close = Persistence.close

    class FailingExecutionService:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("build failed")

    async def fail_input_close(_input: object) -> None:
        raise RuntimeError("input cleanup failed")

    async def count_state_close(current: Persistence) -> None:
        nonlocal state_close_calls
        state_close_calls += 1
        await original_state_close(current)

    monkeypatch.setattr(factory, "DefaultExecutionService", FailingExecutionService)
    monkeypatch.setattr(factory.ExecutionInputMaterializer, "close", fail_input_close)
    monkeypatch.setattr(Persistence, "close", count_state_close)

    with pytest.raises(RuntimeError, match="build failed"):
        async with Persistence.open("lifecycle", storage=state) as persistence:
            await factory.compose_runtime_components(
                persistence=persistence,
                features=model_features(create_model_binding(api='openai', model="test-model")),
            )

    assert state_close_calls == 1
    assert state_owners[0].ready is False


@pytest.mark.asyncio
async def test_runtime_composition_defers_task_recovery_to_explicit_call(
    state_owners: list[Persistence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from linktools.ai.runtime import Runtime
    from linktools.ai.task.engine import TaskEngine

    state = PersistenceStorage.in_memory()
    state_close_calls = 0
    original_state_close = Persistence.close

    async def fail_restore(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("restore failed")

    async def count_state_close(current: Persistence) -> None:
        nonlocal state_close_calls
        state_close_calls += 1
        await original_state_close(current)

    monkeypatch.setattr(Persistence, "close", count_state_close)

    async with Persistence.open("lifecycle", storage=state) as persistence:
        monkeypatch.setattr(persistence.task.admissions, "list_recoverable_page", fail_restore)
        async with Runtime.open(persistence=persistence, features=model_features(
            create_model_binding(api="openai", model="test-model"),
        )), TaskEngine.open(persistence=persistence) as engine:
            assert state_close_calls == 0
            assert persistence.ready is True
            with pytest.raises(RuntimeError, match="restore failed"):
                await engine.recover_pending()
        assert state_close_calls == 0
        assert persistence.ready is True
    assert state_close_calls == 1
    assert state_owners[0].ready is False


@pytest.mark.asyncio
@pytest.mark.parametrize("primary", (ValueError("body secret"), asyncio.CancelledError()))
async def test_persistence_cleanup_finishes_under_repeated_cancellation(
    monkeypatch: pytest.MonkeyPatch, primary: BaseException,
) -> None:
    import linktools.ai.persistence._runtime_state as persistence_module

    entered = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    logger = _CaptureLogger()
    original_close = Persistence.close

    async def close_with_failure(state: Persistence) -> None:
        entered.set()
        await release.wait()
        await original_close(state)
        closed.set()
        raise RuntimeError("cleanup secret")

    monkeypatch.setattr(Persistence, "close", close_with_failure)
    monkeypatch.setattr(persistence_module, "_logger", logger)

    async def use_persistence() -> None:
        async with Persistence.open("lifecycle", storage=PersistenceStorage.in_memory()):
            raise primary

    task = asyncio.create_task(use_persistence())
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    assert not closed.is_set()
    release.set()
    with pytest.raises(type(primary)) as raised:
        await task
    assert raised.value is primary
    assert closed.is_set()
    assert logger.errors
    assert all("secret" not in message for message in logger.errors)
