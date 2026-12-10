import asyncio
from dataclasses import dataclass, replace
from datetime import datetime
from time import perf_counter

import httpx

from .client import RequestResult, run_inference

@dataclass(frozen=True)
class BatchResult:
    """Raw results and elapsed time of one batch."""

    results: list[RequestResult]
    elapsed_s: float

    # Batch context used when comparing rounds
    concurrency: int = 1
    warmup: bool = False
    started_at: str | None = None

async def run_batch(
    client: httpx.AsyncClient,
    *,
    model: str,
    prompts: list[str],
    concurrency: int = 1,
    provider: str = "ollama",
    warmup: bool = False,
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
        provider: Inference service protocol, see ``client.PROVIDERS``.
        warmup: Whether this batch is a warmup stage.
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
        request_id: int,
        prompt: str,
    ) -> tuple[float, float, RequestResult]:

        async with sem:

            start = perf_counter()

            result = await run_inference(
                client,
                model=model,
                prompt=prompt,
                provider=provider,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )

            end = perf_counter()

            # Tag the record with its position in this batch
            return start, end, replace(
                result,
                request_id=request_id,
            )

    # Record the batch start in local time with an offset
    started_at = datetime.now().astimezone().isoformat()

    # Execute all requests concurrently, preserving dispatch order
    records = await asyncio.gather(
        *(
            run_one(index, prompt)
            for index, prompt in enumerate(prompts)
        )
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
        concurrency=concurrency,
        warmup=warmup,
        started_at=started_at,
    )
