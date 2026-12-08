import asyncio
from unittest.mock import patch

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


def test_collection_error():

    with patch(
        TARGET,
        side_effect=FileNotFoundError("nvidia-smi"),
    ):

        with pytest.raises(
            FileNotFoundError,
            match="nvidia-smi",
        ):
            asyncio.run(
                monitor_gpu(asyncio.Event())
            )