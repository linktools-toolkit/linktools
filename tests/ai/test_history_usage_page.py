#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution usage pages preserve authorization and committed request coverage."""

from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from linktools.ai.core import AuthorizationAction, Page, Principal, ResourceRef, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import (ExecutionView, ListExecutionRequest, UsageSummary, project_execution_view)
from linktools.ai.history import History
from linktools.ai.persistence import Persistence, PersistenceDomain, PersistenceStorage
from linktools.ai.persistence._model_interaction import StagedModelInteraction

from .test_model_capture_reads import _NAMESPACE, _publish
from .test_step_projection import _execution


_PRINCIPAL = Principal("caller", "tenant", "service")


async def _seed(state: Persistence, execution_id: str, *, durable_trace: bool = True) -> str:
    await state.execution.executions.create_execution(replace(
        _execution(), execution_id=execution_id, root_execution_id=execution_id,
        durable_trace=durable_trace, principal_id="owner",
    ))
    return (await _publish(state, execution_id=execution_id)).agent_run_id


@pytest.mark.asyncio
async def test_usage_page_captures_only_committed_positions_in_bounded_sql_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "history.db"
    storage = PersistenceStorage.sqlite(path)
    async with Persistence.open(_NAMESPACE, tenant_id="tenant", storage=storage) as state:
        long_id = await _seed(state, "long")
        await _seed(state, "short")
        # A staged request is visible to its producer, not to committed history readers.
        def stage(sequence: int) -> None:
            state.run_store.stage_model_interaction(StagedModelInteraction(
                long_id, sequence, sequence, "agent", None, {}, None, None, None, "RUNNING",
                None, None, None, _execution().created_at, None,
            ))
        for sequence in range(2, 502):
            stage(sequence)
        await state.run_store.flush_execution_projection(long_id, execution_id="long")
        stage(502)
        async with History.open(persistence=state) as history:
            archive = state.run_store.read_store(PersistenceDomain.TRACE)
            read = archive.read_captured_model_interactions
            sizes: list[int] = []

            async def track(positions: tuple[tuple[str, int], ...]):
                sizes.append(len(positions))
                return await read(positions)

            monkeypatch.setattr(archive, "read_captured_model_interactions", track)
            request = ListExecutionRequest(principal=_PRINCIPAL, limit=30)
            selects = 0

            def count_selects(_conn, _cursor, sql, _parameters, _context, _many):
                nonlocal selects
                if sql.lstrip().upper().startswith(("SELECT", "WITH")):
                    selects += 1

            event.listen(Engine, "before_cursor_execute", count_selects)
            try:
                listed = await history.list_executions(request)
                expected = tuple([
                    (view.execution_id, await history.usage(view.execution_id, principal=_PRINCIPAL))
                    for view in listed.items
                ])
                baseline = selects
                selects = 0
                page = await history.list_execution_usage(request)
                assert selects < baseline
            finally:
                event.remove(Engine, "before_cursor_execute", count_selects)
            assert page.items == expected
            assert dict(page.items)["long"].logical_requests == 501
            assert sizes == [500, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("disappears_at", ("header", "observation", "owner_denied", None))
async def test_usage_page_rechecks_authoritative_owners_before_reading_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disappears_at: str | None,
) -> None:
    storage = PersistenceStorage.sqlite(tmp_path / "history.db")
    async with Persistence.open(_NAMESPACE, tenant_id="tenant", storage=storage) as state:
        for execution_id in ("one", "two", "other"):
            await _seed(state, execution_id)
        repository = state.execution.executions
        checks: dict[str, int] = {}

        class Authorization(TenantAuthorizationPolicy):
            async def authorize(self, principal: Principal, action: AuthorizationAction, resource: ResourceRef) -> None:
                await super().authorize(principal, action, resource)
                checks[resource.id] = checks.get(resource.id, 0) + 1
                if resource.id == "other" or (
                    disappears_at == "owner_denied" and resource.id == "two" and checks["two"] == 2
                ):
                    raise AIError(ErrorCode.AUTHORIZATION_DENIED)

        original = repository.get_headers if disappears_at == "header" else repository.get_observations
        async def missing(ids: tuple[str, ...], *, tenant_id: str):
            assert set(ids) == {"one", "two"}
            values = await original(ids, tenant_id=tenant_id)
            return {key: value for key, value in values.items() if key != "two"}

        if disappears_at == "header":
            monkeypatch.setattr(repository, "get_headers", missing)
        elif disappears_at == "observation":
            monkeypatch.setattr(repository, "get_observations", missing)
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        if disappears_at:
            async def not_authorized(*args, **kwargs):
                raise AssertionError("must authorize each selected execution before reading history")
            monkeypatch.setattr(archive, "capture_history", not_authorized)
        async with History.open(persistence=state, authorization=Authorization("tenant")) as history:
            request = ListExecutionRequest(principal=_PRINCIPAL, limit=30)
            if disappears_at is None:
                assert {key for key, _ in (await history.list_execution_usage(request)).items} == {"one", "two"}
            else:
                with pytest.raises(AIError) as caught:
                    await history.list_execution_usage(request)
                assert caught.value.code is ErrorCode.AUTHORIZATION_DENIED


@pytest.mark.asyncio
async def test_usage_page_retains_transient_owner_and_fails_on_missing_committed_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = PersistenceStorage.sqlite(tmp_path / "history.db")
    async with Persistence.open(_NAMESPACE, tenant_id="tenant", storage=storage) as state:
        durable_id = await _seed(state, "durable")
        transient_id = await _seed(state, "transient", durable_trace=False)
        archive = state.run_store.read_store(PersistenceDomain.TRACE)

        class Transient:
            async def capture_history(self, ids):
                assert ids == (transient_id,)
                return await archive.capture_history(ids)

            async def list_model_interactions(self, *, agent_run_id, after_model_request_seq, limit):
                assert agent_run_id == transient_id
                return await archive.list_model_interactions(
                    agent_run_id=agent_run_id, after_model_request_seq=after_model_request_seq, limit=limit,
                )

        original = archive.read_captured_model_interactions
        async def check(positions):
            assert positions == ((durable_id, 1),)
            return await original(positions)

        monkeypatch.setattr(archive, "read_captured_model_interactions", check)
        async with History.open(persistence=state) as history:
            monkeypatch.setattr(history._service._reader, "_transient_store", Transient())
            request = ListExecutionRequest(principal=_PRINCIPAL, limit=30)
            expected = await history.usage("transient", principal=_PRINCIPAL)

            async def require_batched_observations(*args, **kwargs):
                raise AssertionError("must reuse the fresh authorized observation")

            monkeypatch.setattr(state.execution.executions, "get_view", require_batched_observations)
            page = await history.list_execution_usage(request)
            assert dict(page.items)["transient"] == expected
            assert dict(page.items)["durable"].logical_requests == 1
            await archive.state_store.mutate(lambda tx: tx.delete_record(archive._interaction_key(durable_id, 1)))
            with pytest.raises(AIError) as caught:
                await history.list_execution_usage(request)
            assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_usage_page_composes_custom_service_with_list_cursor() -> None:
    class CustomService:
        async def list(self, request: ListExecutionRequest) -> Page[ExecutionView]:
            assert request.cursor == "page"
            return Page((project_execution_view(_execution()),), "next")

        async def usage(self, execution_id: str, *, principal: Principal) -> UsageSummary:
            assert execution_id == "execution"
            assert principal == _PRINCIPAL
            return UsageSummary(logical_requests=1, succeeded_requests=1)

    history = History(CustomService(), tenant_id="tenant")
    page = await history.list_execution_usage(ListExecutionRequest(principal=_PRINCIPAL, cursor="page"))
    assert page == Page((("execution", UsageSummary(logical_requests=1, succeeded_requests=1)),), "next")
