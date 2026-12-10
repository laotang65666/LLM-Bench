import json

import pytest

from llm_bench.__main__ import main
from llm_bench.compare import (
    disclosable_differences,
    format_comparison,
    load_sweep,
)


def group(concurrency=1, tps=22.95, ttft=50.66, tpot=43.54, lat=11155.3):

    return {
        "concurrency": concurrency,
        "rounds": 2,
        "total_requests": 6,
        "successful_requests": 6,
        "failed_requests": 0,
        "success_rate": 1.0,
        "output_tokens_per_second": {"count": 2, "median": tps, "min": tps, "max": tps},
        "ttft_mean_ms": {"count": 2, "median": ttft, "min": ttft, "max": ttft},
        "tpot_mean_ms": {"count": 2, "median": tpot, "min": tpot, "max": tpot},
        "latency_mean_ms": {"count": 2, "median": lat, "min": lat, "max": lat},
    }


def write_sweep(
    folder,
    *,
    name="s1",
    deployment="host",
    provider="ollama",
    model="qwen",
    prompt="hello",
    max_tokens=256,
    warmup=1,
    parallel=1,
    gpu="NVIDIA GeForce RTX 4060",
    driver="550.54",
    groups=None,
    environment=True,
):

    folder.mkdir()

    (folder / "config.json").write_text(
        json.dumps({
            "name": name,
            "provider": provider,
            "deployment": deployment,
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "requests_per_round": 3,
            "warmup_per_round": warmup,
            "server_parallel": parallel,
        }),
        encoding="utf-8",
    )

    (folder / "summary.json").write_text(
        json.dumps({
            "name": name,
            "provider": provider,
            "deployment": deployment,
            "model": model,
            "groups": groups if groups is not None else [group()],
        }),
        encoding="utf-8",
    )

    if environment:

        (folder / "environment.json").write_text(
            json.dumps({
                "started": {
                    "gpus": [{"name": gpu, "driver_version": driver}],
                },
                "ended": None,
            }),
            encoding="utf-8",
        )

    return folder


def test_load_sweep(tmp_path):

    record = load_sweep(write_sweep(tmp_path / "a"))

    assert record.name == "s1"

    assert record.deployment == "host"

    assert record.gpu == "NVIDIA GeForce RTX 4060"

    assert record.driver == "550.54"

    assert record.group(1)["output_tokens_per_second"]["median"] == 22.95

    assert record.group(8) is None


def test_load_sweep_without_environment(tmp_path):
    """Sweeps saved before environment capture must still load."""

    record = load_sweep(write_sweep(tmp_path / "a", environment=False))

    assert record.gpu is None

    assert record.driver is None

    assert record.group(1) is not None


def test_load_sweep_missing_config(tmp_path):

    folder = tmp_path / "broken"

    folder.mkdir()

    with pytest.raises(ValueError, match="config.json"):

        load_sweep(folder)


def test_matching_sweeps_only_warn_about_repeatability(tmp_path):

    a = load_sweep(write_sweep(tmp_path / "a"))

    b = load_sweep(write_sweep(tmp_path / "b"))

    notes = disclosable_differences([a, b])

    assert len(notes) == 1

    assert "repeatability" in notes[0]


def test_differences_are_reported(tmp_path):

    a = load_sweep(write_sweep(tmp_path / "a"))

    b = load_sweep(
        write_sweep(
            tmp_path / "b",
            deployment="docker-bridge",
            driver="551.10",
            gpu="NVIDIA RTX 3090",
        )
    )

    notes = disclosable_differences([a, b])

    text = " | ".join(notes)

    assert "GPU differs" in text

    assert "driver differs" in text

    # Deployment labels now differ, so that note must disappear
    assert "repeatability" not in text


def test_missing_field_is_not_a_difference(tmp_path):
    """A sweep saved without an environment snapshot is unknown, not different."""

    a = load_sweep(write_sweep(tmp_path / "a"))

    b = load_sweep(write_sweep(tmp_path / "b", environment=False))

    notes = disclosable_differences([a, b])

    text = " | ".join(notes)

    assert "GPU not recorded in 1 of 2 sweeps" in text

    assert "differs" not in text


def test_prompt_difference_is_reported(tmp_path):

    a = load_sweep(write_sweep(tmp_path / "a"))

    b = load_sweep(write_sweep(tmp_path / "b", prompt="other"))

    notes = disclosable_differences([a, b])

    assert any("prompt differs" in note for note in notes)


def test_format_comparison_table(tmp_path):

    a = load_sweep(write_sweep(tmp_path / "a", deployment="host"))

    b = load_sweep(
        write_sweep(
            tmp_path / "b",
            deployment="docker-bridge",
            groups=[group(concurrency=2, tps=21.5, ttft=7600.0, tpot=44.0, lat=18900.0)],
        )
    )

    text = format_comparison([a, b])

    assert "Conc" in text

    # Each level lists only the sweeps that actually ran it
    assert "host" in text and "docker-bridge" in text

    assert "22.95" in text

    assert "18900" in text

    # Same model, GPU and driver: only the deployment differs, which is
    # exactly the comparison this table exists for
    assert "controlled fields match" in text


def test_compare_cli(tmp_path, capsys):

    a = write_sweep(tmp_path / "a")

    b = write_sweep(tmp_path / "b", deployment="docker-bridge")

    assert main(["compare", str(a), str(b)]) == 0

    output = capsys.readouterr().out

    assert "sources:" in output

    assert "docker-bridge" in output


def test_compare_cli_requires_a_folder():

    with pytest.raises(SystemExit, match="at least one"):

        main(["compare"])

def test_warmup_difference_is_reported(tmp_path):

    a = load_sweep(write_sweep(tmp_path / "a"))

    b = load_sweep(write_sweep(tmp_path / "b", warmup=0))

    notes = disclosable_differences([a, b])

    assert any("warmup per round differs" in note for note in notes)


def test_single_round_experiment_is_rejected(tmp_path):
    """A run_experiment directory has no groups and must not load silently."""

    folder = tmp_path / "experiment_1"

    folder.mkdir()

    (folder / "config.json").write_text(
        json.dumps({"name": "one", "model": "m", "prompt": "p"}),
        encoding="utf-8",
    )

    (folder / "summary.json").write_text(
        json.dumps({"total_requests": 6, "ttft": {"mean": 50.0}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="groups"):

        load_sweep(folder)

def test_server_parallel_is_recorded_and_disclosed(tmp_path):
    """The one setting that makes a concurrency number interpretable."""

    a = load_sweep(write_sweep(tmp_path / "a", parallel=1))

    b = load_sweep(write_sweep(tmp_path / "b", parallel=2))

    assert a.server_parallel == 1

    notes = disclosable_differences([a, b])

    assert any("server parallelism differs" in note for note in notes)

    assert "parallel 2" in format_comparison([a, b])
