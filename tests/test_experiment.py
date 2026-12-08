import asyncio
import json

from dataclasses import asdict

import httpx
import pytest

from llm_bench.client import RequestResult

from llm_bench.experiment import (
    ExperimentConfig,
    ExperimentResult,
    run_experiment,
)

from llm_bench.metrics import measure_timing
from llm_bench.monitoring.models import GPUSample
from llm_bench.runner import BatchResult


def test_config_round_trip():
    """Verify that experiment configuration survives JSON conversion."""

    config = ExperimentConfig(
        model="demo",
        prompt="test",
        concurrency=2,
    )

    # Convert configuration to JSON and back
    data = json.loads(
        json.dumps(asdict(config))
    )

    # Reconstruct the experiment configuration
    assert ExperimentConfig(**data) == config


@pytest.mark.parametrize(
    "name, value",
    [
        ("num_requests", 0),
        ("concurrency", 0),
        ("warmup_requests", -1),
        ("max_tokens", 0),
        ("temperature", -1),
        ("timeout_s", 0),
        ("gpu_interval_s", float("nan")),
    ],
)
def test_invalid_config(name, value):

    with pytest.raises(ValueError, match=name):

        ExperimentConfig(
            model="demo",
            prompt="test",
            **{name: value},
        )


@pytest.mark.parametrize("n", [0, 1])
def test_summary_excludes_warmup(n):

    config = ExperimentConfig(
        model="demo",
        prompt="test",
        num_requests=1,
        warmup_requests=n,
    )

    # Simulate a formal request
    request = RequestResult(
        model="demo",
        timing=measure_timing(
            [100, 1900],
            2000,
            100,
        ),
        output_tokens=100,
    )

    # Simulate an optional warmup request
    warmup = None

    if n:

        cold = RequestResult(
            model="demo",
            timing=measure_timing(
                [5000, 7900],
                8000,
                60,
            ),
            output_tokens=60,
        )

        warmup = BatchResult(
            results=[cold],
            elapsed_s=8.0,
        )

    # Build experiment result
    result = ExperimentResult(
        config=config,

        formal=BatchResult(
            results=[request],
            elapsed_s=2.0,
        ),

        formal_started_at="2026-12-08T12:00:00+08:00",
        formal_ended_at="2026-12-08T12:00:02+08:00",

        gpu_samples=[],

        warmup=warmup,
    )

    # Verify formal performance metrics
    summary = result.summary

    assert summary.total_requests == 1

    assert summary.elapsed_s == 2.0

    assert summary.output_tokens_per_second == 50.0

    assert summary.ttft.mean == 100

@pytest.mark.parametrize(
    "warmups, fail_first",
    [
        (0, False),
        (1, False),
        (1, True),
    ],
)
def test_run_experiment(
    monkeypatch,
    warmups,
    fail_first,
):

    # Record HTTP requests
    calls = []

    # Record whether monitoring stopped
    stopped = []

    # Simulate GPU monitoring
    async def fake_monitor(stop, interval_s):

        await stop.wait()

        stopped.append(True)

        return [
            GPUSample(
                timestamp="t1",
                gpu_index=0,
            )
        ]

    # Replace real GPU monitoring
    monkeypatch.setattr(
        "llm_bench.experiment.monitor_gpu",
        fake_monitor,
    )

    # Simulate Ollama inference service
    def handler(request):

        calls.append(request)

        if fail_first and len(calls) == 1:
            return httpx.Response(500)

        return httpx.Response(
            200,
            json={
                "response": "OK",
                "done": True,
                "eval_count": 1,
            },
        )

    async def run():

        config = ExperimentConfig(
            model="demo",
            prompt="test",
            num_requests=2,
            concurrency=2,
            warmup_requests=warmups,
        )

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await asyncio.wait_for(
                run_experiment(client, config),
                timeout=2,
            )

    # Verify warmup failure
    if fail_first:

        with pytest.raises(
            RuntimeError,
            match="Warmup failed",
        ):
            asyncio.run(run())

        assert len(calls) == 1

    # Verify successful experiment
    else:

        result = asyncio.run(run())

        assert len(calls) == warmups + 2

        assert (
            result.warmup is None
        ) == (warmups == 0)

        assert result.summary.total_requests == 2

        assert result.summary.successful_requests == 2

        assert len(result.gpu_samples) == 1

    # Monitoring must stop in all cases
    assert stopped == [True]