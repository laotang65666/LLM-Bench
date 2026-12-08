import asyncio

from llm_bench.monitoring.monitor import monitor_gpu


async def main():

    # Create stop signal
    stop = asyncio.Event()

    # Start GPU monitoring
    task = asyncio.create_task(
        monitor_gpu(
            stop,
            interval_s=1.0,
        )
    )

    print("GPU monitoring started")

    try:

        # Simulate an inference task
        print("Running inference simulation...")

        await asyncio.sleep(3.5)

    finally:

        # Notify the monitoring task to stop
        stop.set()

        # Wait for monitoring to finish
        samples = await task

    print("GPU monitoring stopped")

    print("\n===== GPU Samples =====")

    for s in samples:

        print(
            f"{s.timestamp} | "
            f"GPU {s.gpu_index} | "
            f"{s.memory_used_mib} MiB | "
            f"{s.utilization_pct}% | "
            f"{s.temperature_c} C | "
            f"{s.power_w} W"
        )

    print("\n===== Summary =====")
    print("Total samples:", len(samples))


if __name__ == "__main__":
    asyncio.run(main())