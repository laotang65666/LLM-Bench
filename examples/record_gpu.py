import asyncio

from llm_bench.monitoring.monitor import monitor_gpu
from llm_bench.storage import (
    create_experiment_dir,
    save_gpu_csv,
)


async def main():

    # Create experiment directory
    folder = create_experiment_dir()

    path = folder / "gpu.csv"

    # Create stop signal
    stop = asyncio.Event()

    # Get the running event loop
    loop = asyncio.get_running_loop()

    print("Recording GPU for 10 seconds...")

    # Schedule automatic stop
    timer = loop.call_later(10.0, stop.set)

    try:

        # Start GPU monitoring
        samples = await monitor_gpu(
            stop,
            interval_s=1.0,
        )

    finally:

        # Clean up the scheduled callback
        timer.cancel()

    # Save GPU monitoring results
    save_gpu_csv(path, samples)

    # Display experiment information
    print("Total samples:", len(samples))

    print("Saved to:", path.resolve())


if __name__ == "__main__":
    asyncio.run(main())