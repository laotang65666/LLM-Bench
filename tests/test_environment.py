import asyncio
import json
from dataclasses import asdict

import httpx
import pytest

from llm_bench import environment as env
from llm_bench.environment import (
    capture_environment,
    probe_service,
)


def fake_run(stdout="", error=None):

    class Result:
        def __init__(self, text):
            self.stdout = text

    def run(command, **kwargs):

        if error is not None:
            raise error

        return Result(stdout)

    return run


def test_gpu_sample_parsed(monkeypatch):

    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run(
            "NVIDIA GeForce RTX 4060 Laptop GPU, 550.54, 8188, 46, 80.00, 2100, 8.9\n"
        ),
    )

    snapshot = capture_environment()

    assert len(snapshot.gpus) == 1

    assert snapshot.gpus[0]["name"].startswith("NVIDIA GeForce")

    # Numbers are normalized; identifiers stay strings
    assert snapshot.gpus[0]["memory.total"] == 8188

    assert snapshot.gpus[0]["driver_version"] == "550.54"

    assert snapshot.gpus[0]["clocks.max.sm"] == 2100

    # A healthy GPU query must not add a failure note
    assert not any("nvidia-smi" in note for note in snapshot.notes)


def test_gpu_missing_cells_become_null(monkeypatch):

    # Real cards report unsupported fields this way instead of a number
    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run("NVIDIA RTX 3090, 550.54, 24576, [N/A], [Not Supported], N/A, 8.6\n"),
    )

    snapshot = capture_environment()

    gpu = snapshot.gpus[0]

    assert gpu["temperature.gpu"] is None

    assert gpu["power.limit"] is None

    assert gpu["clocks.max.sm"] is None

    # A genuine zero must survive as zero
    assert gpu["memory.total"] == 24576


def test_gpu_zero_is_kept(monkeypatch):

    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run("NVIDIA RTX 3090, 550.54, 0, 0, 0, 0, 0\n"),
    )

    gpu = capture_environment().gpus[0]

    assert gpu["memory.total"] == 0

    assert gpu["temperature.gpu"] == 0


def test_missing_nvidia_smi_is_recorded(monkeypatch):

    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run(error=FileNotFoundError("nvidia-smi")),
    )

    snapshot = capture_environment()

    assert snapshot.gpus == [{"error": "FileNotFoundError"}]

    assert any("nvidia-smi" in note for note in snapshot.notes)


def test_unexpected_gpu_columns(monkeypatch):

    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run("only, three, columns\n"),
    )

    snapshot = capture_environment()

    assert snapshot.gpus[0]["error"] == "unexpected nvidia-smi output"

    assert snapshot.notes


def test_snapshot_is_json_serializable(monkeypatch):

    monkeypatch.setattr(
        env.subprocess,
        "run",
        fake_run("gpu, 1, 2, 3, 4, 5, 6\n"),
    )

    snapshot = capture_environment(
        service={"provider": "ollama", "reachable": True}
    )

    data = json.loads(json.dumps(asdict(snapshot)))

    assert data["service"]["provider"] == "ollama"

    assert "psutil" in data["host"]

    assert isinstance(data["host"]["psutil"], bool)

    assert data["python"].count(".") == 2


def run_probe(handler, provider):

    async def run():

        async with httpx.AsyncClient(
            base_url="http://stub",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await probe_service(client, provider)

    return asyncio.run(run())


def test_probe_ollama():

    def handler(request):

        if request.url.path == "/api/tags":

            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:7b"}, {"name": "bge-m3"}]},
            )

        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:7b"}]},
        )

    result = run_probe(handler, "ollama")

    assert result["reachable"] is True

    assert result["models"] == ["qwen2.5:7b", "bge-m3"]

    # The resident list tells us whether the weights were already loaded
    assert result["resident"] == ["qwen2.5:7b"]


def test_probe_openai():

    def handler(request):

        assert request.url.path == "/v1/models"

        return httpx.Response(
            200,
            json={"data": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]},
        )

    result = run_probe(handler, "openai")

    assert result["reachable"] is True

    assert result["models"] == ["Qwen/Qwen2.5-7B-Instruct"]


def test_probe_failure_is_recorded():

    def handler(request):

        return httpx.Response(503)

    result = run_probe(handler, "openai")

    assert result["reachable"] is False

    assert result["models_error"] == "HTTPStatusError"


def test_probe_unknown_provider():

    result = run_probe(lambda request: httpx.Response(200), "vllm")

    assert result["reachable"] is False

    assert result["provider"] == "vllm"

def test_probe_uses_versioned_path_for_v1_base():

    seen = []

    def handler(request):

        seen.append(request.url.path)

        return httpx.Response(200, json={"data": [{"id": "m"}]})

    async def run():

        async with httpx.AsyncClient(
            base_url="http://stub/v1",
            transport=httpx.MockTransport(handler),
        ) as client:

            return await probe_service(client, "openai")

    result = asyncio.run(run())

    assert result["reachable"] is True

    # The client base already carries /v1, so it must not be added twice
    assert seen == ["/v1/models"]
