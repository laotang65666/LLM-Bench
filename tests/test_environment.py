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

    assert snapshot.gpus[0]["memory.total"] == "8188"

    assert snapshot.gpus[0]["clocks.max.sm"] == "2100"

    # A healthy GPU query must not add a failure note
    assert not any("nvidia-smi" in note for note in snapshot.notes)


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
