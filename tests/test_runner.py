import asyncio
import json

import httpx
import pytest

from llm_bench.runner import run_batch


def test_run_batch_sequential():

    # Record received prompts
    seen = []

    # Simulate an Ollama inference server
    def handler(request):

        payload = json.loads(request.content)

        prompt = payload["prompt"]

        seen.append(prompt)

        token_counts = {
            "A": 3,
            "B": 5,
        }

        return httpx.Response(
            200,
            json={
                "response": "OK",
                "done": True,
                "done_reason": "stop",
                "eval_count": token_counts[prompt],
            },
        )

    async def run():

        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=transport,
        ) as client:

            return await run_batch(
                client=client,
                model="demo",
                prompts=["A", "B", "A"],
                concurrency=1,
            )

    batch = asyncio.run(run())

    # Check execution order
    assert seen == ["A", "B", "A"]

    # Check result count
    assert len(batch.results) == 3

    # All requests should succeed
    assert all(r.success for r in batch.results)

    # Check actual output token counts
    assert [
        r.output_tokens for r in batch.results
    ] == [3, 5, 3]

    # Check batch duration
    assert batch.elapsed_s > 0


@pytest.mark.parametrize("concurrency", [1, 2, 3, 8])
def test_run_batch_concurrency_limit(concurrency):

    prompts = ["A", "B", "C", "D", "E"]

    # Concurrency counters
    active = 0
    peak = 0

    async def handler(request):

        nonlocal active, peak

        # A request enters the server
        active += 1

        peak = max(peak, active)

        try:

            # Allow other tasks to run
            await asyncio.sleep(0)

            return httpx.Response(
                200,
                json={
                    "response": "OK",
                    "done": True,
                    "eval_count": 1,
                },
            )

        finally:

            # A request leaves the server
            active -= 1

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_batch(
                client=client,
                model="demo",
                prompts=prompts,
                concurrency=concurrency,
            )

    batch = asyncio.run(run())

    # Verify result count
    assert len(batch.results) == len(prompts)

    # Verify all requests succeeded
    assert all(r.success for r in batch.results)

    # Verify all requests finished
    assert active == 0

    # Verify peak concurrency
    assert peak == min(concurrency, len(prompts))


def test_run_batch_partial_failure():

    prompts = list("ABCDEFGHIJ")

    seen = []

    async def handler(request):

        prompt = json.loads(request.content)["prompt"]

        seen.append(prompt)

        await asyncio.sleep(0)

        # Simulate a timeout
        if prompt == "B":

            raise httpx.ReadTimeout(
                "mock timeout",
                request=request,
            )

        # Simulate an HTTP 500 error
        if prompt == "D":

            return httpx.Response(500)

        # Normal response
        return httpx.Response(
            200,
            json={
                "response": "OK",
                "done": True,
                "eval_count": 1,
            },
        )

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_batch(
                client=client,
                model="demo",
                prompts=prompts,
                concurrency=3,
            )

    batch = asyncio.run(run())

    # Every request should be sent exactly once
    assert sorted(seen) == sorted(prompts)

    # All results should be preserved
    assert len(batch.results) == 10

    # Eight requests should succeed
    assert sum(
        r.success for r in batch.results
    ) == 8

    # Check failed requests and their error types
    errors = {
        prompt: result.error_type
        for prompt, result in zip(
            prompts,
            batch.results,
            strict=True,
        )
        if not result.success
    }

    assert errors == {
        "B": "timeout",
        "D": "http_error",
    }


def test_batch_metadata():

    def handler(request):

        return httpx.Response(
            200,
            json={
                "response": "OK",
                "done": True,
                "eval_count": 1,
            },
        )

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_batch(
                client=client,
                model="demo",
                prompts=["A", "B", "C"],
                concurrency=2,
                warmup=True,
            )

    batch = asyncio.run(run())

    # Batch context is recorded for later comparison
    assert batch.concurrency == 2

    assert batch.warmup is True

    assert batch.started_at is not None

    # Each record keeps the position it was dispatched with
    assert [
        r.request_id for r in batch.results
    ] == [0, 1, 2]

    # Per-request wall clock supports aligning GPU samples
    assert all(r.started_at for r in batch.results)

    assert all(r.finished_at for r in batch.results)

    assert all(r.provider == "ollama" for r in batch.results)


def test_batch_openai_provider():

    stream = (
        'data: {"choices": [{"delta": {"content": "A"}}]}\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}],'
        ' "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n'
        'data: [DONE]\n'
    )

    def handler(request):

        # The adapter must switch protocol, not just payload fields
        assert request.url.path == "/v1/chat/completions"

        return httpx.Response(200, text=stream)

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_batch(
                client=client,
                model="demo",
                prompts=["A", "B"],
                concurrency=2,
                provider="openai",
            )

    batch = asyncio.run(run())

    assert [r.success for r in batch.results] == [True, True]

    assert [r.output_tokens for r in batch.results] == [1, 1]

    assert all(r.provider == "openai" for r in batch.results)