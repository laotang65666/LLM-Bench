import csv
import json

import pytest

from llm_bench.client import RequestResult
from llm_bench.experiment import (
    ExperimentConfig,
    ExperimentResult,
)
from llm_bench.metrics import measure_timing
from llm_bench.monitoring.models import GPUSample
from llm_bench.runner import BatchResult
from llm_bench.storage import (
    create_experiment_dir,
    save_json,
    save_gpu_csv,
    save_experiment,
)
def test_unique_dirs(tmp_path):

    root = tmp_path / "results"

    a = create_experiment_dir(root)
    b = create_experiment_dir(root)

    assert a.is_dir()
    assert b.is_dir()

    assert a != b

    assert a.parent == b.parent == root


def test_json_round_trip(tmp_path):

    path = tmp_path / "config.json"

    data = {
        "prompt": "介绍操作系统",
        "concurrency": 2,
    }

    save_json(path, data)

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == data


def test_no_overwrite(tmp_path):

    path = tmp_path / "requests.json"

    save_json(path, [1])

    with pytest.raises(FileExistsError):
        save_json(path, [2])

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == [1]


def test_invalid_number(tmp_path):

    path = tmp_path / "summary.json"

    with pytest.raises(ValueError):
        save_json(path, {"tps": float("nan")})

    assert not path.exists()


def test_gpu_csv_multi_gpu(tmp_path):

    path = tmp_path / "gpu.csv"

    samples = [
        GPUSample(
            timestamp="t1",
            gpu_index=0,
            memory_total_mib=8192,
            memory_used_mib=2048,
            power_w=0.0,
        ),
        GPUSample(
            timestamp="t1",
            gpu_index=1,
        ),
    ]

    save_gpu_csv(path, samples)

    with path.open(
        encoding="utf-8",
        newline="",
    ) as f:

        rows = list(csv.DictReader(f))

    assert [r["gpu_index"] for r in rows] == ["0", "1"]

    assert rows[0]["memory_usage_pct"] == "25.0"

    assert rows[0]["power_w"] == "0.0"

    assert rows[1]["power_w"] == ""

    assert rows[1]["memory_usage_pct"] == ""

def test_gpu_csv_empty(tmp_path):

    path = tmp_path / "gpu.csv"

    save_gpu_csv(path, [])

    with path.open(
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        assert "gpu_index" in reader.fieldnames

        assert "memory_usage_pct" in reader.fieldnames

        assert list(reader) == []


def test_gpu_csv_no_overwrite(tmp_path):

    path = tmp_path / "gpu.csv"

    path.write_text(
        "original",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):

        save_gpu_csv(path, [])

    assert path.read_text(
        encoding="utf-8"
    ) == "original"


@pytest.mark.parametrize("n", [0, 1])
def test_save_experiment(tmp_path, n):

    # Create experiment configuration
    config = ExperimentConfig(
        model="demo",
        prompt="test",
        num_requests=2,
        warmup_requests=n,
    )

    # Simulate a successful request
    ok = RequestResult(
        model="demo",
        timing=measure_timing(
            [100, 200], 220, 2
        ),
        output_tokens=2,
    )

    # Simulate a failed request
    failed = RequestResult(
        model="demo",
        timing=measure_timing(
            [], 500, None
        ),
        error_type="timeout",
    )

    # Build experiment result
    result = ExperimentResult(
        config=config,

        warmup=BatchResult(
            [ok], 0.22
        ) if n else None,

        formal=BatchResult(
            [ok, failed], 1.0
        ),

        formal_started_at="2026-12-08T12:00:00+08:00",
        formal_ended_at="2026-12-08T12:00:01+08:00",

        gpu_samples=[
            GPUSample(
                timestamp="t1",
                gpu_index=0,
                power_w=18.5,
            )
        ],
    )

    # Save experiment
    folder = save_experiment(result, tmp_path)

    # Read JSON files
    def read(name):

        return json.loads(
            (folder / name).read_text(
                encoding="utf-8"
            )
        )

    # Check configuration
    assert ExperimentConfig(**read("config.json")) == config

    # Check warmup results
    data = read("requests.json")

    if n:
        assert data["warmup"]["elapsed_s"] == 0.22
    else:
        assert data["warmup"] is None

    # Check formal requests
    first, second = data["formal"]["results"]

    assert first["success"] is True
    assert second["success"] is False
    assert second["error_type"] == "timeout"

    # Check performance summary
    summary = read("summary.json")

    assert summary["total_requests"] == 2

    assert summary["success_rate"] == 0.5

    assert summary["formal_started_at"] == result.formal_started_at

    assert summary["formal_ended_at"] == result.formal_ended_at

    # Check GPU samples
    with (folder / "gpu.csv").open(
        encoding="utf-8",
        newline="",
    ) as f:

        assert next(csv.DictReader(f))["power_w"] == "18.5"