import asyncio
import json

import httpx
import pytest

from llm_bench.startup import (
    StartupConfig,
    measure_startup,
    resident_models,
    service_ready,
)
from llm_bench.storage import save_startup


MODEL = "qwen2.5:7b"


class GenerateStream(httpx.AsyncByteStream):
    """One short Ollama stream that reports a load duration."""

    def __init__(self, load_ns):

        self.load_ns = load_ns

    async def __aiter__(self):

        yield (
            json.dumps({
                "response": "A",
                "done": False,
            }) + "\n"
        ).encode("utf-8")

        yield (
            json.dumps({
                "response": "B",
                "done": True,
                "eval_count": 2,
                "prompt_eval_count": 3,
                "load_duration": self.load_ns,
                "total_duration": 2_000_000,
                "prompt_eval_duration": 1_000_000,
                "eval_duration": 900_000,
            }) + "\n"
        ).encode("utf-8")


class Fake:
    """Tiny stateful stand-in for an inference service."""

    def __init__(self, resident=(), ready=True, load_ns=0, fail_probes=False):

        self.resident = list(resident)

        self.ready = ready

        self.load_ns = load_ns

        self.fail_probes = fail_probes

        self.calls = []

    def handler(self, request):

        path = request.url.path

        self.calls.append((request.method, path))

        if self.fail_probes and path != "/api/generate":

            return httpx.Response(503)

        if path == "/api/tags":

            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        if path == "/api/ps":

            return httpx.Response(
                200,
                json={"models": [{"name": name} for name in self.resident]},
            )

        if path == "/v1/models":

            return httpx.Response(200, json={"data": [{"id": MODEL}]})

        if path == "/api/generate":

            body = json.loads(request.content)

            if body.get("keep_alive") == 0:

                self.resident = []

                return httpx.Response(200, json={"done": True})

            return httpx.Response(
                200,
                stream=GenerateStream(self.load_ns),
            )

        return httpx.Response(404)


def make_config(**overrides):

    data = {
        "model": MODEL,
        "prompt": "hello",
        "poll_interval_s": 0.01,
        "ready_timeout_s": 1.0,
        "timeout_s": 5.0,
        "unload_timeout_s": 1.0,
    }

    data.update(overrides)

    return StartupConfig(**data)


def run_startup(fake, config):

    async def run():

        async with httpx.AsyncClient(
            base_url="http://stub",
            transport=httpx.MockTransport(fake.handler),
        ) as client:

            return await measure_startup(client, config)

    return asyncio.run(run())


def test_hot_startup(monkeypatch):
    """A resident model reports no load and is not a cold start."""

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[MODEL], load_ns=0)

    result = run_startup(fake, make_config())

    assert result.cold is False

    assert result.ready_s <= 1.0

    assert result.first_token_ms is not None

    assert result.load_ms == 0.0

    assert any("already resident" in note for note in result.notes)


def test_cold_startup(monkeypatch):
    """An absent model makes the first request pay the load."""

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[], load_ns=5_500_000_000)

    result = run_startup(fake, make_config())

    assert result.cold is True

    assert result.load_ms == 5500.0

    assert not any("already resident" in note for note in result.notes)

    # The measurement itself still succeeded
    assert result.request.success


def test_unload_first_releases_and_reports(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[MODEL], load_ns=4_000_000_000)

    result = run_startup(fake, make_config(unload_first=True))

    assert result.unload_s is not None

    # After unloading, the truth is a cold start
    assert result.cold is True

    assert ("POST", "/api/generate") in fake.calls


def test_unload_is_ignored_for_openai(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[MODEL])

    # The OpenAI route cannot report or release residency
    result = run_startup(
        fake,
        make_config(provider="openai", unload_first=True),
    )

    assert result.cold is None

    assert any("unload_first ignored" in note for note in result.notes)

    assert any("does not report resident models" in note for note in result.notes)


def test_openai_readiness_uses_models_endpoint(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[MODEL])

    result = run_startup(fake, make_config(provider="openai"))

    assert ("GET", "/v1/models") in fake.calls

    assert result.ready_s >= 0.0


def test_ready_timeout(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(fail_probes=True)

    with pytest.raises(RuntimeError, match="did not answer"):

        run_startup(
            fake,
            make_config(ready_timeout_s=0.05),
        )


def test_service_ready_and_residency_helpers():

    fake = Fake(resident=[MODEL])

    async def run():

        async with httpx.AsyncClient(
            base_url="http://stub",
            transport=httpx.MockTransport(fake.handler),
        ) as client:

            ready = await service_ready(client, "ollama")

            names = await resident_models(client, "ollama")

            unknown = await resident_models(client, "openai")

            return ready, names, unknown

    ready, names, unknown = asyncio.run(run())

    assert ready is True

    assert names == [MODEL]

    assert unknown is None


def test_model_name_matching_ignores_implicit_tag(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    # The server omits the tag, the configuration spells out ":latest"
    fake = Fake(resident=["qwen2.5"], load_ns=0)

    result = run_startup(fake, make_config(model="qwen2.5:latest"))

    assert result.cold is False


def test_a_different_tag_is_a_different_model(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    # Asking for 7b must not be satisfied by a server that only has the base name
    fake = Fake(resident=["qwen2.5"], load_ns=0)

    result = run_startup(fake, make_config(model="qwen2.5:7b"))

    assert result.cold is True


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("model", "  ", "model"),
        ("prompt", "", "prompt"),
        ("provider", "vllm", "provider"),
        ("deployment", " ", "deployment"),
        ("poll_interval_s", 0, "poll_interval_s"),
        ("ready_timeout_s", float("inf"), "ready_timeout_s"),
        ("timeout_s", 0, "timeout_s"),
        ("unload_timeout_s", -1, "unload_timeout_s"),
        ("max_tokens", 0, "max_tokens"),
        ("temperature", -1, "temperature"),
        ("unload_first", "yes", "unload_first"),
    ],
)
def test_invalid_config(name, value, expected):

    with pytest.raises(ValueError, match=expected):

        make_config(**{name: value})


def test_save_startup(tmp_path, monkeypatch):

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    fake = Fake(resident=[], load_ns=5_500_000_000)

    result = run_startup(fake, make_config())

    folder = save_startup(result, tmp_path)

    saved = json.loads(
        (folder / "startup.json").read_text(encoding="utf-8")
    )

    assert saved["cold"] is True

    assert saved["load_ms"] == 5500.0

    assert saved["ready_s"] >= 0.0

    assert saved["request"]["success"] is True

    # The settings round-trip through their own file
    config = json.loads(
        (folder / "config.json").read_text(encoding="utf-8")
    )

    assert StartupConfig(**config) == result.config

    # Snapshots are present but may be empty when capture was patched out
    environment = json.loads(
        (folder / "environment.json").read_text(encoding="utf-8")
    )

    assert environment == {"started": None, "ended": None}
