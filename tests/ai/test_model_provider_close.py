#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
from importlib import import_module

import httpx2
import pytest
from pydantic_ai import Agent

from linktools.ai.model import create_model_binding


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ("openai", "anthropic"))
@pytest.mark.parametrize("scenario", ("failed", "cancelled", "cancelled_failed"))
async def test_provider_close_keeps_transport_owned(
    monkeypatch: pytest.MonkeyPatch, api: str, scenario: str,
) -> None:
    cancel_exit = scenario != "failed"
    close_fails = scenario != "cancelled"
    pytest.importorskip(api)
    provider = import_module(f"linktools.ai.model._{api}")
    started, proceed, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    failure = RuntimeError("fixture transport close failed")
    settling: asyncio.Task[None] | None = None

    def dispatch(request: httpx2.Request) -> httpx2.Response:
        if api == "anthropic":
            assert request.url.path.endswith("/messages")
            return httpx2.Response(200, json={
                "id": "fixture", "type": "message", "role": "assistant", "model": "fixture",
                "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })
        assert request.url.path.endswith("/chat/completions")
        return httpx2.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 1, "model": "fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    class Transport(httpx2.MockTransport):
        closed = False

        async def aclose(self) -> None:
            nonlocal settling
            if self is transports[0]:
                settling = asyncio.current_task()
                started.set()
                await proceed.wait()
                self.closed = True
                finished.set()
                if close_fails:
                    raise failure
            else:
                self.closed = True

    transports: list[Transport] = []

    def client(**kwargs: object) -> httpx2.AsyncClient:
        transport = Transport(dispatch)
        transports.append(transport)
        return httpx2.AsyncClient(transport=transport, **kwargs)

    monkeypatch.setattr(provider, "DefaultAsyncHttpxClient", client)
    model = create_model_binding(api=api, model="fixture", api_key="synthetic",
                                 base_url="https://mock.invalid/v1", max_retries=0).materialize()
    first, last = Agent(model), Agent(model)
    ready, release = asyncio.Event(), asyncio.Event()

    async def overlap() -> None:
        async with last:
            assert (await last.run("mock second")).output == "ok"
            ready.set()
            await release.wait()

    async def reopen(arriving: asyncio.Event) -> None:
        later = Agent(model)
        arriving.set()
        async with later:
            assert finished.is_set()
            assert (await later.run("mock replacement")).output == "ok"

    tasks: list[asyncio.Task[None]] = []
    try:
        async with asyncio.timeout(10):
            async with first:
                assert (await first.run("mock first")).output == "ok"
                running = asyncio.create_task(overlap())
                tasks.append(running)
                await ready.wait()
            assert len(transports) == 1 and not started.is_set()
            release.set()
            await started.wait()

            if cancel_exit:
                running.cancel()
                # The caller must exit while the transport remains deliberately paused.
                done, _ = await asyncio.wait((running,), timeout=1)
                assert running in done
                with pytest.raises(asyncio.CancelledError):
                    await running
                assert not finished.is_set()

                arriving = asyncio.Event()
                abandoned = asyncio.create_task(reopen(arriving))
                tasks.append(abandoned)
                await arriving.wait()
                assert not abandoned.done() and len(transports) == 1
                abandoned.cancel()
                done, _ = await asyncio.wait((abandoned,), timeout=1)
                assert abandoned in done
                with pytest.raises(asyncio.CancelledError):
                    await abandoned
                assert not finished.is_set() and len(transports) == 1

            arriving = asyncio.Event()
            awaiting = asyncio.create_task(reopen(arriving))
            tasks.append(awaiting)
            await arriving.wait()
            assert not awaiting.done() and len(transports) == 1
            proceed.set()
            if not cancel_exit:
                with pytest.raises(RuntimeError) as caught:
                    await running
                assert caught.value is failure
            if close_fails:
                with pytest.raises(RuntimeError, match="Previous model HTTP client close did not complete"):
                    await awaiting
                assert len(transports) == 1 and transports[0].closed
            else:
                await awaiting
                assert len(transports) == 2 and all(transport.closed for transport in transports)
    finally:
        proceed.set()
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if settling is not None and settling not in tasks:
            await asyncio.gather(settling, return_exceptions=True)
