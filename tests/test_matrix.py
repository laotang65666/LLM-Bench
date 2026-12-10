import asyncio
import csv
import json
import subprocess
import sys

import httpx
import pytest

from llm_bench.environment import EnvironmentSnapshot
from llm_bench.matrix import (
    MatrixConfig,
    plan_rounds,
    plan_text,
    run_matrix,
    total_requests,
)
from llm_bench.monitoring.models import GPUSample
from llm_bench.storage import save_matrix


def make_config(**overrides):

    data = {
        "name": "demo",
        "model": "demo-model",
        "prompt": "hello",
        "concurrency": (1, 2),
        "repeats": 2,
        "requests_per_round": 3,
        "warmup_per_round": 1,
    }

    data.update(overrides)

    return MatrixConfig(**data)


def test_plan_rotates_order():

    rounds = plan_rounds(make_config(repeats=3))

    assert [
        (r.index, r.repeat, r.concurrency) for r in rounds
    ] == [
        (0, 0, 1),
        (1, 0, 2),
        (2, 1, 2),
        (3, 1, 1),
        (4, 2, 1),
        (5, 2, 2),
    ]


def test_plan_without_rotation():

    rounds = plan_rounds(make_config(repeats=2, rotate=False))

    assert [
        (r.repeat, r.concurrency) for r in rounds
    ] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
    ]


def test_plan_single_level():

    rounds = plan_rounds(
        make_config(concurrency=(2,), repeats=3)
    )

    assert [r.concurrency for r in rounds] == [2, 2, 2]

    assert [r.index for r in rounds] == [0, 1, 2]


def test_total_requests():

    # 4 rounds, each 3 formal plus 1 warmup request
    assert total_requests(make_config()) == 16


def test_plan_text_preview():

    text = plan_text(make_config())

    assert "rounds: 4" in text

    assert "total requests: 16" in text

    assert "#3 repeat 1 concurrency 1" in text


def test_concurrency_is_stored_as_tuple():

    config = make_config(
        concurrency=[1, 4],
        requests_per_round=6,
    )

    assert config.concurrency == (1, 4)

    # Only tuples can be compared for equality after a JSON round trip
    assert MatrixConfig(
        **json.loads(json.dumps({
            "name": config.name,
            "model": config.model,
            "prompt": config.prompt,
            "provider": config.provider,
            "deployment": config.deployment,
            "concurrency": list(config.concurrency),
            "repeats": config.repeats,
            "requests_per_round": config.requests_per_round,
            "warmup_per_round": config.warmup_per_round,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "timeout_s": config.timeout_s,
            "gpu_interval_s": config.gpu_interval_s,
            "rotate": config.rotate,
        }))
    ) == config


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("name", "  ", "name"),
        ("model", "", "model"),
        ("prompt", "", "prompt"),
        ("deployment", "", "deployment"),
        ("provider", "transformers", "provider"),
        ("concurrency", (), "concurrency"),
        ("concurrency", (0,), "concurrency"),
        ("concurrency", (1, 1), "concurrency"),
        ("repeats", 0, "repeats"),
        ("warmup_per_round", -1, "warmup_per_round"),
        ("max_tokens", 0, "max_tokens"),
        ("requests_per_round", 1, "requests_per_round"),
        ("timeout_s", 0, "timeout_s"),
        ("gpu_interval_s", float("nan"), "gpu_interval_s"),
        ("temperature", -1, "temperature"),
        ("rotate", "yes", "rotate"),
    ],
)
def test_invalid_config(name, value, expected):

    with pytest.raises(ValueError, match=expected):

        make_config(**{name: value})


def test_requests_below_concurrency_rejected():

    # Level 2 cannot run inside a round of one request
    with pytest.raises(ValueError, match="requests_per_round"):

        make_config(concurrency=(2,), requests_per_round=1)


class EchoStream(httpx.AsyncByteStream):
    async def __aiter__(self):

        yield b'{"response":"A","done":false}\n'

        yield b'{"response":"B","done":true,"eval_count":2}\n'


def handler(request):

    return httpx.Response(200, stream=EchoStream())


def patch_monitor(monkeypatch):

    calls = []

    async def fake_monitor(stop, interval_s):

        calls.append(interval_s)

        await stop.wait()

        return [
            GPUSample(timestamp="t1", gpu_index=0),
        ]

    monkeypatch.setattr(
        "llm_bench.matrix.monitor_gpu",
        fake_monitor,
    )

    return calls


def patch_environment(monkeypatch, models=("demo-model",)):

    async def fake_probe(client, provider, timeout_s=5.0):

        return {
            "provider": provider,
            "reachable": True,
            "models": list(models),
        }

    def fake_capture(service=None):

        return EnvironmentSnapshot(
            captured_at="2026-12-10T13:00:00+09:00",
            python="3.12.10",
            platform={"system": "Test"},
            host={"cpu_count": 8, "psutil": False},
            gpus=[{"name": "stub"}],
            service=service or {},
        )

    monkeypatch.setattr(
        "llm_bench.matrix.probe_service",
        fake_probe,
    )

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        fake_capture,
    )


def run_matrix_mock(monkeypatch, config):

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_matrix(client, config)

    return asyncio.run(run())


def test_run_matrix_tags_rounds(monkeypatch):

    calls = patch_monitor(monkeypatch)

    patch_environment(monkeypatch)

    result = run_matrix_mock(monkeypatch, make_config())

    assert len(result.rounds) == 4

    # Machine state is captured on both sides of the sweep
    assert result.environment_start is not None

    assert result.environment_end is not None

    assert result.environment_start.service["models"] == ["demo-model"]

    # Monitoring restarted for every round
    assert len(calls) == 4

    assert [
        r.round.concurrency for r in result.rounds
    ] == [1, 2, 2, 1]

    for round_ in result.rounds:

        # Formal stage keeps the planned size and concurrency
        assert len(round_.formal.results) == 3

        assert round_.formal.concurrency == round_.round.concurrency

        assert round_.formal.warmup is False

        # Warmup is serial and labelled
        assert round_.warmup is not None

        assert round_.warmup.concurrency == 1

        assert round_.warmup.warmup is True

        assert all(
            r.round_index == round_.round.index
            for r in round_.formal.results
        )

        assert all(
            sample.round_index == round_.round.index
            for sample in round_.gpu_samples
        )


def test_run_matrix_warmup_failure(monkeypatch):

    patch_monitor(monkeypatch)

    patch_environment(monkeypatch)

    def failing(request):

        return httpx.Response(500)

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(failing),
        ) as client:

            return await run_matrix(client, make_config())

    with pytest.raises(RuntimeError, match="Warmup failed"):

        asyncio.run(run())


def test_save_matrix_writes_artifacts(monkeypatch, tmp_path):

    patch_monitor(monkeypatch)

    patch_environment(monkeypatch)

    config = make_config(repeats=2)

    result = run_matrix_mock(monkeypatch, config)

    # Command line callers pass a plain string
    folder = save_matrix(result, str(tmp_path))

    # Configuration round-trips
    saved = json.loads(
        (folder / "config.json").read_text(encoding="utf-8")
    )

    assert MatrixConfig(**saved) == config

    # Rounds keep execution order and both stage records
    rounds = json.loads(
        (folder / "rounds.json").read_text(encoding="utf-8")
    )

    assert [r["concurrency"] for r in rounds["rounds"]] == [1, 2, 2, 1]

    first = rounds["rounds"][0]

    assert first["warmup"]["warmup"] is True

    assert first["formal"]["concurrency"] == 1

    assert first["formal"]["results"][0]["round_index"] == 0

    # Summary aggregates by concurrency level
    summary = json.loads(
        (folder / "summary.json").read_text(encoding="utf-8")
    )

    assert summary["name"] == "demo"

    assert [g["concurrency"] for g in summary["groups"]] == [1, 2]

    assert [g["rounds"] for g in summary["groups"]] == [2, 2]

    assert summary["total_requests"] == 12

    # Every GPU sample carries its round
    with (folder / "gpu.csv").open(
        encoding="utf-8",
        newline="",
    ) as f:

        rows = list(csv.DictReader(f))

    assert [r["round_index"] for r in rows] == ["0", "1", "2", "3"]

    # Environment snapshots surround the sweep
    environment = json.loads(
        (folder / "environment.json").read_text(encoding="utf-8")
    )

    assert environment["started"]["python"] == "3.12.10"

    assert environment["started"]["service"]["reachable"] is True

    assert environment["ended"]["notes"] == []


def test_preview_cli(tmp_path):

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_bench",
            "preview",
            "--concurrency",
            "1,2",
            "--repeats",
            "2",
            "--requests",
            "6",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == 0, proc.stderr

    assert "rounds: 4" in proc.stdout

    assert "total requests: 28" in proc.stdout

    # Preview must not touch the network or create files
    assert list(tmp_path.iterdir()) == []


def test_invalid_cli_levels():

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_bench",
            "preview",
            "--concurrency",
            "one",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == 2

    assert "concurrency" in proc.stderr

def test_bad_frame_does_not_abort_the_sweep(monkeypatch):
    """One malformed response must stay a failed request, not kill the run."""

    patch_monitor(monkeypatch)

    patch_environment(monkeypatch)

    calls = {"count": 0}

    good = (
        'data: {"choices": [{"delta": {"content": "A"}}]}\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}],'
        ' "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n'
        'data: [DONE]\n'
    )

    bad = 'data: {"choices": [{"delta": "oops"}]}\n'

    def handler(request):

        calls["count"] += 1

        body = bad if calls["count"] == 1 else good

        return httpx.Response(200, text=body)

    config = make_config(
        concurrency=(1,),
        repeats=2,
        requests_per_round=2,
        warmup_per_round=0,
        provider="openai",
    )

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await run_matrix(client, config)

    result = asyncio.run(run())

    # Both rounds ran to completion
    assert len(result.rounds) == 2

    first = result.rounds[0].formal.results

    assert len(first) == 2

    assert sorted(r.success for r in first) == [False, True]

    assert [r.error_type for r in first if not r.success] == [
        "invalid_response"
    ]

    # The sweep continued into the second round
    assert len(result.rounds[1].formal.results) == 2

def test_server_parallel_defaults_to_none():

    config = MatrixConfig(
        name="demo",
        model="demo-model",
        prompt="hello",
        requests_per_round=1,
    )

    assert config.server_parallel is None


def test_server_parallel_round_trips():

    config = make_config(server_parallel=2)

    assert MatrixConfig(
        **{
            "name": config.name,
            "model": config.model,
            "prompt": config.prompt,
            "provider": config.provider,
            "deployment": config.deployment,
            "server_parallel": config.server_parallel,
            "concurrency": list(config.concurrency),
            "repeats": config.repeats,
            "requests_per_round": config.requests_per_round,
            "warmup_per_round": config.warmup_per_round,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "timeout_s": config.timeout_s,
            "gpu_interval_s": config.gpu_interval_s,
            "rotate": config.rotate,
            "slo": None,
        }
    ) == config


@pytest.mark.parametrize("value", [0, -1, "2", 1.5])
def test_invalid_server_parallel(value):

    with pytest.raises(ValueError, match="server_parallel"):

        make_config(server_parallel=value)
