import asyncio
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import argparse

import httpx

from llm_bench.runner import run_batch
from llm_bench.stats import summarize_requests


PROMPT = "请用300字左右介绍计算机操作系统的主要功能。"

OPTIONS = dict(
    model="qwen2.5:7b-instruct-q4_K_M",
    max_tokens=256,
    temperature=0,
    timeout_s=180,
)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Ollama concurrency levels 1 and 2."
    )
    parser.add_argument("--order", choices=("2,1", "1,2"), default="2,1")
    parser.add_argument(
        "--requests",
        type=int,
        default=6,
        help="Measured requests per concurrency level.",
    )
    parser.add_argument(
        "--both-orders",
        action="store_true",
        help="Run the selected order, then run its reverse.",
    )
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    return args


async def main(order: tuple[int, int], requests: int):

    # Create an independent experiment directory
    folder = Path("results") / datetime.now().strftime(
        "local_%Y%m%d_%H%M%S_%f"
    )

    folder.mkdir(parents=True)

    print("Results:", folder.resolve())

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        trust_env=False,
    ) as client:

        # Two concurrency levels
        for c in order:

            # Warmup and formal measurement
            for phase in ["warmup", "formal"]:

                n = 1 if phase == "warmup" else requests

                limit = 1 if phase == "warmup" else c

                print(
                    f"Round {c} | {phase} | {n} requests",
                    flush=True,
                )

                # Record experiment start time
                start = datetime.now().astimezone().isoformat()

                # Run inference batch
                batch = await run_batch(
                    client,
                    prompts=[PROMPT] * n,
                    concurrency=limit,
                    **OPTIONS,
                )

                # Record experiment end time
                end = datetime.now().astimezone().isoformat()

                # Calculate performance metrics
                s = summarize_requests(
                    batch.results,
                    batch.elapsed_s,
                )

                # Build experiment report
                report = {
                    "phase": phase,
                    "concurrency": limit,
                    "start": start,
                    "end": end,
                    "prompt": PROMPT,
                    "options": OPTIONS,
                    "results": [
                        dict(asdict(r), success=r.success)
                        for r in batch.results
                    ],
                    "summary": asdict(s),
                }

                # Save JSON report
                path = folder / f"c{c}_{phase}.json"

                path.write_text(
                    json.dumps(
                        report,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                # Display results
                if phase == "warmup":

                    r = batch.results[0]

                    if not r.success:
                        raise SystemExit(
                            f"Warmup failed: {r.error_type}"
                        )

                    print(
                        "Warmup TTFT (ms):",
                        r.timing.ttft_ms,
                    )

                else:

                    print(
                        json.dumps(
                            asdict(s),
                            indent=2,
                        )
                    )

async def run_comparisons(order: tuple[int, int], requests: int, both_orders: bool):
    await main(order, requests)
    if both_orders:
        reverse_order = (order[1], order[0])
        await main(reverse_order, requests)


if __name__ == "__main__":
    args = parse_args()
    order = (2, 1) if args.order == "2,1" else (1, 2)
    asyncio.run(run_comparisons(order, args.requests, args.both_orders))