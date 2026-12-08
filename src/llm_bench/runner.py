import asyncio
from dataclasses import dataclass
from time import perf_counter

import httpx

from .client import RequestResult, run_inference

@dataclass(frozen=True)
class BatchResult:
    """Raw results and elapsed time of one batch."""

    results: list[RequestResult]
    elapsed_s: float

async def run_batch(
    client: httpx.AsyncClient,
    *,
    model: str,
    prompts: list[str],
    concurrency: int = 1,
    max_tokens: int = 256,
    temperature: float = 0,
    timeout_s: float = 180,
) -> BatchResult:
    """
    Execute a batch of inference requests.

    Args:
        client: Shared asynchronous HTTP client.
        model: Target model name.
        prompts: Input prompts for this batch.
        concurrency: Maximum number of active requests.
        max_tokens: Maximum output tokens per request.
        temperature: Sampling temperature.
        timeout_s: Timeout for each request in seconds.

    Returns:
        A BatchResult containing request results
        and the elapsed batch duration.

    Raises:
        ValueError: If concurrency is less than 1
            or the prompt list is empty.
    """

    # Validate parameters
    if concurrency < 1:
        raise ValueError(
            "concurrency must be at least 1"
        )

    if not prompts:
        raise ValueError(
            "prompts must not be empty"
        )

    # Create concurrency limiter
    sem = asyncio.Semaphore(concurrency)

    # Execute a single inference request
    async def run_one(
        prompt: str,
    ) -> tuple[float, float, RequestResult]:

        async with sem:

            start = perf_counter()

            result = await run_inference(
                client,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )

            end = perf_counter()

            return start, end, result

    # Execute all requests concurrently
    records = await asyncio.gather(
        *(run_one(p) for p in prompts)
    )

    # Calculate batch elapsed time
    first_start = min(
        start for start, _, _ in records
    )

    last_end = max(
        end for _, end, _ in records
    )

    # Return batch results
    return BatchResult(
        results=[
            result for _, _, result in records
        ],
        elapsed_s=last_end - first_start,
    )    