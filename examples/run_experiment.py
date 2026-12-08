import asyncio

import httpx

from llm_bench.experiment import (
    ExperimentConfig,
    run_experiment,
)

from llm_bench.storage import save_experiment


def fmt(value):
    """Format optional numerical metrics."""

    return "N/A" if value is None else f"{value:.2f}"


async def main():

    # Define experiment configuration
    config = ExperimentConfig(
        model="qwen2.5:7b-instruct-q4_K_M",
        prompt="请用300字左右介绍计算机操作系统的主要功能。",
        num_requests=6,
        concurrency=1,
        warmup_requests=1,
        max_tokens=256,
        temperature=0,
        timeout_s=180,
        gpu_interval_s=1.0,
    )

    # Display experiment configuration
    print("=" * 55)
    print("            LLM-Bench")
    print("     Inference Performance Benchmark")
    print("=" * 55)

    print(f"Model: {config.model}")
    print(f"Warmup: {config.warmup_requests}")
    print(f"Formal requests: {config.num_requests}")
    print(f"Concurrency: {config.concurrency}")
    print(f"Max tokens: {config.max_tokens}")
    print(f"Temperature: {config.temperature}")
    print(f"GPU interval: {config.gpu_interval_s} s")

    print("\nRunning experiment...")
    print("GPU monitoring enabled")

    # Create HTTP client
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        trust_env=False,
    ) as client:

        # Execute the complete experiment
        result = await run_experiment(
            client,
            config,
        )

    # Save experiment results
    folder = save_experiment(result)

    # Calculate performance summary
    s = result.summary

    print("\n" + "=" * 55)
    print("          Experiment Results")
    print("=" * 55)

    # Request statistics
    print(
        f"Success: "
        f"{s.successful_requests}/{s.total_requests}"
    )

    print(f"Failed: {s.failed_requests}")

    print(f"Elapsed: {s.elapsed_s:.2f} s")

    # Throughput metrics
    print("\n----- Throughput -----")

    print(
        f"RPS: "
        f"{fmt(s.requests_per_second)} requests/s"
    )

    print(
        f"Output: "
        f"{fmt(s.output_tokens_per_second)} tokens/s"
    )

    # Latency metrics
    print("\n----- Latency -----")

    print(f"Mean TTFT: {fmt(s.ttft.mean)} ms")

    print(f"P95 TTFT: {fmt(s.ttft.p95)} ms")

    print(f"Mean TPOT: {fmt(s.tpot.mean)} ms/token")

    print(
        f"Mean latency: "
        f"{fmt(s.client_duration.mean)} ms"
    )

    print(
        f"P95 latency: "
        f"{fmt(s.client_duration.p95)} ms"
    )

    # GPU monitoring statistics
    print("\n----- GPU Monitoring -----")

    print(f"GPU samples: {len(result.gpu_samples)}")

    # Output directory
    print("\n----- Saved Results -----")

    print(folder.resolve())

    print("=" * 55)

    if s.failed_requests:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())