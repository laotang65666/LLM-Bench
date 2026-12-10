"""Tests for the standalone plotting tool.

The tool is not part of the ``llm_bench`` package, so it is loaded from its
path. matplotlib is optional in the project environment, therefore the whole
module is skipped when it is unavailable; run it with an interpreter that has
matplotlib to exercise these checks.
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "plot_sweep.py"
)


@pytest.fixture(scope="module")
def plot():

    spec = importlib.util.spec_from_file_location(
        "plot_sweep",
        MODULE_PATH,
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def metric(median, low=None, high=None, count=1):

    return {
        "count": count,
        "median": median,
        "min": median if low is None else low,
        "max": median if high is None else high,
    }


def test_metric_points_keeps_zero(plot):
    """A measured zero is data, not a missing sample."""

    groups = [
        {"concurrency": 1, "ttft_mean_ms": metric(0.0)},
        {"concurrency": 2, "ttft_mean_ms": metric(50.0)},
    ]

    points = plot.metric_points(groups, "ttft_mean_ms")

    assert [point[0] for point in points] == [1, 2]

    assert points[0][1] == 0.0


def test_metric_points_skips_empty(plot):

    groups = [
        {"concurrency": 1, "ttft_mean_ms": {"count": 0, "median": None}},
        {"concurrency": 2},
        "not-a-group",
    ]

    assert plot.metric_points(groups, "ttft_mean_ms") == []


def test_error_bars_zero_spread_stays_zero(plot):
    """A single round must not invent a whisker."""

    lower, upper = plot.error_bars(
        [(1, 100.0, 100.0, 100.0)],
        log_scale=True,
    )

    assert lower == [0.0]

    assert upper == [0.0]


def test_error_bars_clamp_crossing_lower_bound(plot):

    lower, upper = plot.error_bars(
        [(1, 100.0, 0.0, 200.0)],
        log_scale=True,
    )

    assert 0.0 < lower[0] < 100.0

    assert lower[0] == pytest.approx(99.9)

    assert upper[0] == 100.0


def test_gpu_samples_are_split_by_card(plot, tmp_path):

    path = tmp_path / "gpu.csv"

    path.write_text(
        "timestamp,gpu_index,round_index,utilization_pct\n"
        "2026/12/10 13:00:00.000,0,0,10\n"
        "2026/12/10 13:00:00.000,1,0,90\n"
        "2026/12/10 13:00:01.000,0,0,12\n",
        encoding="utf-8",
    )

    samples = plot.load_gpu_samples(path)

    assert set(samples) == {(0, 0), (0, 1)}

    assert len(samples[(0, 0)]) == 2

    assert samples[(0, 1)][0][1] == 90.0


def test_request_span_needs_its_own_timestamps(plot):
    """Without request timestamps nothing is drawn at the round start."""

    assert plot.request_span({"timing": {"client_duration_ms": 10.0}}) is None

    span = plot.request_span({
        "started_at": "2026-12-10T13:00:00+09:00",
        "finished_at": "2026-12-10T13:00:01.500000+09:00",
    })

    assert span is not None

    assert (span[1] - span[0]).total_seconds() == pytest.approx(1.5)


def test_request_span_falls_back_to_client_duration(plot):

    span = plot.request_span({
        "started_at": "2026-12-10T13:00:00+09:00",
        "timing": {"client_duration_ms": 250.0},
    })

    assert span is not None

    assert (span[1] - span[0]).total_seconds() == pytest.approx(0.25)


def test_latency_figure_uses_median_and_falls_back(plot, tmp_path):

    modern = [{
        "concurrency": 1,
        "latency_median_ms": metric(1000.0),
        "latency_p95_ms": metric(1200.0),
    }]

    legacy = [{
        "concurrency": 1,
        "latency_mean_ms": metric(1100.0),
        "latency_p95_ms": metric(1200.0),
    }]

    first = tmp_path / "modern.png"

    second = tmp_path / "legacy.png"

    plot.plot_latency_percentiles(modern, first)

    plot.plot_latency_percentiles(legacy, second)

    assert first.stat().st_size > 0

    assert second.stat().st_size > 0


def test_figures_handle_empty_groups(plot, tmp_path):

    throughput = tmp_path / "throughput.png"

    plot.plot_throughput([], throughput)

    assert throughput.stat().st_size > 0
