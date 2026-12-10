import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

from llm_bench.campaign import (
    CampaignConfig,
    Target,
    _write_manifest,
    run_campaign,
)
from llm_bench.matrix import MatrixConfig, run_matrix


TARGETS = (
    {"deployment": "host", "base_url": "http://host"},
    {"deployment": "docker-host", "base_url": "http://docker-host"},
    {"deployment": "docker-bridge", "base_url": "http://docker-bridge"},
)


def campaign(**overrides):

    data = {
        "name": "colossus",
        "model": "qwen2.5:7b",
        "prompt": "hello",
        "targets": TARGETS,
        "concurrency": (1, 2, 4, 8, 16),
        "repeats": 3,
    }

    data.update(overrides)

    return CampaignConfig(**data)


def test_forty_five_round_plan():

    config = campaign()

    assert config.rounds_per_target() == 15

    assert config.total_rounds() == 45

    assert len(config.targets) == 3

    # Each target keeps the shared workload but its own label
    first = config.matrix_config(config.targets[0])

    assert first.deployment == "host"

    assert first.concurrency == (1, 2, 4, 8, 16)

    assert first.repeats == 3


def test_targets_are_coerced_from_mappings():

    config = campaign()

    assert all(isinstance(target, Target) for target in config.targets)


def test_duplicate_labels_are_rejected():

    with pytest.raises(ValueError, match="distinct deployment labels"):

        campaign(targets=[TARGETS[0], TARGETS[0]])


def test_workload_must_cover_the_highest_level():

    with pytest.raises(ValueError, match="requests_per_round"):

        campaign(requests_per_round=4)


def test_empty_targets_rejected():

    with pytest.raises(ValueError, match="targets must not be empty"):

        campaign(targets=[])


class Stream(httpx.AsyncByteStream):
    async def __aiter__(self):

        yield b'{"response":"A","done":false}\n'

        yield (
            b'{"response":"B","done":true,"eval_count":2,'
            b'"prompt_eval_count":3,"load_duration":0,'
            b'"total_duration":2000000,"prompt_eval_duration":1000000,'
            b'"eval_duration":900000}\n'
        )


def handler(request):

    return httpx.Response(200, stream=Stream())


def make_client(base_url):

    return httpx.AsyncClient(
        base_url=base_url,
        transport=httpx.MockTransport(handler),
    )


def run(config, **kwargs):

    async def main():

        return await run_campaign(make_client, config, **kwargs)

    return asyncio.run(main())


@pytest.fixture(autouse=True)
def no_environment_probe(monkeypatch):

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    monkeypatch.setattr(
        "llm_bench.matrix.monitor_gpu",
        _quiet_monitor,
    )


async def _quiet_monitor(stop, interval_s):

    await stop.wait()

    return []


def test_each_target_is_saved_separately(tmp_path):

    config = campaign(
        concurrency=(1, 2),
        repeats=1,
        requests_per_round=2,
        warmup_per_round=0,
    )

    seen = []

    result = run(
        config,
        root=tmp_path,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert len(result.entries) == 3

    assert [entry.target.deployment for entry in result.entries] == [
        "host",
        "docker-host",
        "docker-bridge",
    ]

    # Two rounds per target, six in total, reported as one running count
    assert seen[-1] == (6, 6)

    # Every sweep sits in its own folder under the campaign
    for entry in result.entries:

        assert entry.folder.parent == result.parent

        assert (entry.folder / "summary.json").is_file()

    manifest = json.loads(
        (result.parent / "campaign.json").read_text(encoding="utf-8")
    )

    assert manifest["planned_rounds"] == 6

    assert manifest["finished"] is True

    assert [item["deployment"] for item in manifest["targets"]] == [
        "host",
        "docker-host",
        "docker-bridge",
    ]


def test_stop_between_targets_keeps_finished_ones(tmp_path):

    config = campaign(
        concurrency=(1,),
        repeats=1,
        requests_per_round=1,
        warmup_per_round=0,
    )

    stop = asyncio.Event()

    def progress(done, total):

        # Ask to stop after the first target finishes
        if done >= 1:

            stop.set()

    result = run(config, root=tmp_path, progress=progress, stop=stop)

    assert result.cancelled is True

    # The one target that finished is on disk, the rest never started
    assert len(result.entries) == 1

    manifest = json.loads(
        (result.parent / "campaign.json").read_text(encoding="utf-8")
    )

    assert manifest["finished"] is False

    assert len(manifest["targets"]) == 1

    # The partial run is still readable: manifest plus one sweep folder
    assert result.parent.is_dir()


def test_run_matrix_persists_round_before_progress_and_on_failure(tmp_path):
    """rounds.json is written before progress() fires and survives a later error."""

    sweep_dir = tmp_path / "sweep_demo"

    calls = {"n": 0}

    def flaky_handler(request):
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        calls["n"] += 1
        # Round 0: warmup + formal (2 calls) succeed.
        # Round 1: warmup (3rd call) fails with 500.
        if calls["n"] >= 3:
            return httpx.Response(500)
        return httpx.Response(200, stream=Stream())

    seen_on_disk_during_progress = []

    def on_progress(done, total):
        data = json.loads(
            (sweep_dir / "rounds.json").read_text(encoding="utf-8")
        )
        seen_on_disk_during_progress.append((done, total, len(data["rounds"])))

    config = MatrixConfig(
        name="incremental",
        model="qwen2.5:7b",
        prompt="hello",
        concurrency=(1,),
        repeats=2,
        requests_per_round=1,
        warmup_per_round=1,
        gpu_interval_s=60.0,
    )

    async def main():
        async with httpx.AsyncClient(
            base_url="http://stub",
            transport=httpx.MockTransport(flaky_handler),
        ) as client:
            return await run_matrix(
                client,
                config,
                progress=on_progress,
                folder=sweep_dir,
            )

    with pytest.raises(RuntimeError, match="Warmup failed"):
        asyncio.run(main())

    # Round 0 was already flushed to rounds.json before progress(1, 2) ran
    assert seen_on_disk_during_progress == [(1, 2, 1)]

    final_rounds = json.loads(
        (sweep_dir / "rounds.json").read_text(encoding="utf-8")
    )

    assert len(final_rounds["rounds"]) == 1

    assert (sweep_dir / "summary.json").is_file()

    assert (sweep_dir / "gpu.csv").is_file()

    # No temporary files left behind
    assert not list(sweep_dir.glob("*.tmp"))


def test_campaign_manifest_rewrite_is_atomic(tmp_path, monkeypatch):
    """campaign.json stays complete and valid even if a rewrite fails."""

    config = campaign(
        concurrency=(1,),
        repeats=1,
        requests_per_round=1,
        warmup_per_round=0,
    )

    result = run(config, root=tmp_path)

    manifest_path = result.parent / "campaign.json"

    original = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert original["finished"] is True

    assert not list(result.parent.glob("*.tmp"))

    # Simulate a crash right at atomic replacement during a subsequent rewrite
    def failing_replace(src, dst):
        raise OSError("disk full during replace")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="disk full"):
        _write_manifest(
            result.parent,
            config,
            [],
            started_at=result.started_at,
            finished=False,
        )

    # Prior valid manifest is untouched and temp file is cleaned up
    after = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert after == original

    assert not list(result.parent.glob("*.tmp"))
