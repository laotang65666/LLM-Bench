import asyncio
import logging
import math

from .models import GPUSample
from .nvidia import collect_gpu_samples


logger = logging.getLogger(__name__)


async def monitor_gpu(
    stop: asyncio.Event,
    interval_s: float = 1.0,
) -> list[GPUSample]:
    """Sample immediately, then periodically until stop is set."""

    # Validate sampling interval
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError(
            "interval_s must be finite and positive"
        )

    # Get the running event loop
    loop = asyncio.get_running_loop()

    # Store all GPU samples
    samples = []

    while not stop.is_set():

        # Calculate the next sampling time
        next_start = loop.time() + interval_s

        # Collect GPU data without blocking the event loop
        try:
            batch = await asyncio.to_thread(collect_gpu_samples)
        except Exception as error:
            logger.warning("GPU sampling failed (%s): %s", type(error).__name__, error)
        else:
            samples.extend(batch)

        # Wait for the stop signal or the next sampling time
        try:

            async with asyncio.timeout_at(next_start):
                await stop.wait()

        except TimeoutError:
            continue

    return samples
