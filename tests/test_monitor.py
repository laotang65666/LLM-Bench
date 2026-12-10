import asyncio
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from llm_bench.monitoring.models import GPUSample
from llm_bench.monitoring.monitor import monitor_gpu


TARGET = "llm_bench.monitoring.monitor.collect_gpu_samples"


@pytest.mark.parametrize(
    "interval",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_interval(interval):

    stop = asyncio.Event()

    stop.set()

    with pytest.raises(ValueError, match="interval_s"):
        asyncio.run(
            monitor_gpu(stop, interval_s=interval)
        )


def test_already_stopped():

    stop = asyncio.Event()

    stop.set()

    with patch(TARGET) as collect:

        assert asyncio.run(monitor_gpu(stop)) == []

        collect.assert_not_called()


def test_two_rounds_two_gpus():

    async def run():

        stop = asyncio.Event()

        loop = asyncio.get_running_loop()

        # Simulate two GPUs and two sampling rounds
        batches = [
            [
                GPUSample(timestamp=t, gpu_index=i)
                for i in (0, 1)
            ]
            for t in ("t1", "t2")
        ]

        pending = iter(batches)

        def collect():

            batch = next(pending)

            if batch is batches[1]:
                loop.call_soon_threadsafe(stop.set)

            return batch

        with patch(TARGET, side_effect=collect) as mock:

            samples = await asyncio.wait_for(
                monitor_gpu(stop, interval_s=0.01),
                timeout=2,
            )

            assert mock.call_count == 2

            assert samples == batches[0] + batches[1]

    asyncio.run(run())


def test_collection_error_recovers_and_logs_failure(caplog):
    sample = GPUSample(timestamp="after failure", gpu_index=0)

    async def run():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        attempts = iter([FileNotFoundError("nvidia-smi"), [sample]])

        def collect():
            outcome = next(attempts)
            if isinstance(outcome, Exception):
                raise outcome
            loop.call_soon_threadsafe(stop.set)
            return outcome

        with patch(TARGET, side_effect=collect) as mock:
            samples = await asyncio.wait_for(monitor_gpu(stop, interval_s=0.01), timeout=2)
        assert mock.call_count == 2
        return samples

    assert asyncio.run(run()) == [sample]
    messages = [
        record.getMessage() for record in caplog.records
        if record.name == "llm_bench.monitoring.monitor"
    ]
    assert len(messages) == 1
    assert "nvidia-smi" in messages[0]


@pytest.fixture
def sweep_plot(monkeypatch):
    """Check the plot's data and axis calls without the optional renderer."""
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.lines",
                 "matplotlib.patches", "matplotlib.ticker"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).resolve().parents[1] / "tools/plot_sweep.py"
    return runpy.run_path(str(path))


def test_timeline_keeps_all_concurrency_levels_in_the_last_repeat(sweep_plot):
    rounds = [
        {"index": index, "repeat": repeat, "concurrency": concurrency}
        for repeat in range(3)
        for index, concurrency in enumerate([1, 2, 4, 8, 16], start=repeat * 5)
    ]
    selected, repeat = sweep_plot["select_rounds"](rounds)
    assert repeat == 2
    assert [item["concurrency"] for item in selected] == [1, 2, 4, 8, 16]


def test_plot_preserves_unknown_gpu_index(sweep_plot, tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(
        "timestamp,round_index,gpu_index,utilization_pct\n"
        "2026/12/08 09:00:00,2,0,25\n"
        "2026/12/08 09:00:01,2,,75\n",
        encoding="utf-8",
    )
    samples = sweep_plot["load_gpu_samples"](path)
    assert [util for _, util in samples[2, 0]] == [25]
    assert [util for _, util in samples[2, None]] == [75]

    ax = Mock()
    sweep_plot["draw_round"](ax, {"index": 2, "started_at": "2026-12-08T09:00:00"}, samples)
    plots = ax.twinx.return_value.plot.call_args_list
    assert [plot.kwargs["label"] for plot in plots] == ["GPU 0", "GPU unknown"]


def test_plot_labels_empty_ttft_panel_and_tpot_units(sweep_plot):
    fig, ttft, tpot = Mock(), Mock(), Mock()
    sweep_plot["plt"].subplots.return_value = (fig, (ttft, tpot))
    sweep_plot["plot_ttft_tpot"](
        [{"concurrency": 1, "tpot_mean_ms": {"count": 1, "median": 12}}],
        "unused.png",
    )
    assert ttft.set_title.call_args.args[0] == "TTFT vs concurrency"
    assert "ms/token" in tpot.set_ylabel.call_args.args[0]
