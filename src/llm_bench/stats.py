import math
from dataclasses import dataclass
from statistics import mean, median, stdev

from .client import RequestResult

@dataclass(frozen=True)
class Distribution:
    """Descriptive statistics for one metric."""

    count: int

    mean: float | None = None
    median: float | None = None
    std: float | None = None

    min: float | None = None
    max: float | None = None

    p95: float | None = None
    p99: float | None = None

@dataclass(frozen=True, kw_only=True)
class RequestSummary:
    """Performance summary of a batch of requests."""

    # Request counts
    total_requests: int
    successful_requests: int
    failed_requests: int

    # Experiment duration
    elapsed_s: float

    # Performance metrics
    success_rate: float | None
    requests_per_second: float | None
    output_tokens_per_second: float | None

    # Latency distributions
    ttft: Distribution
    tpot: Distribution
    client_duration: Distribution

def percentile(
    values: list[float],
    p: float,
) -> float | None:
    """
    Calculate a percentile using the nearest-rank method.

    Args:
        values: A list of numerical observations.
        p: Percentile in the range (0, 100].

    Returns:
        The percentile value, or None if the sample is empty.

    Raises:
        ValueError: If p is outside the valid range.
    """

    # Validate percentile
    if not 0 < p <= 100:
        raise ValueError("p must be in (0, 100]")

    # Handle empty samples
    if not values:
        return None

    # Sort without modifying the original data
    sorted_values = sorted(values)

    # Calculate nearest rank
    rank = math.ceil(len(sorted_values) * p / 100)

    return sorted_values[rank - 1]


def summarize_distribution(
    values: list[float | None],
) -> Distribution:
    """
    Calculate descriptive statistics for a single metric.

    Args:
        values: Numerical observations that may contain
            missing values represented by None.

    Returns:
        A Distribution containing descriptive statistics.
        Missing values are excluded from calculations.
    """

    # Remove missing values but preserve zero
    valid = [
        value for value in values
        if value is not None
    ]

    # Count valid observations
    count = len(valid)

    # Handle empty samples
    if count == 0:
        return Distribution(count=0)

    # Calculate descriptive statistics
    return Distribution(
        count=count,
        mean=mean(valid),
        median=median(valid),
        std=stdev(valid) if count >= 2 else None,
        min=min(valid),
        max=max(valid),
        p95=percentile(valid, 95),
        p99=percentile(valid, 99),
    )


def summarize_requests(
    results: list[RequestResult],
    elapsed_s: float,
) -> RequestSummary:
    """
    Summarize the performance of a batch of requests.

    Args:
        results: Formal request results, excluding warmups.
        elapsed_s: Wall-clock duration of the measured
            experiment in seconds.

    Returns:
        A RequestSummary containing request counts,
        throughput and latency distributions.

    Raises:
        ValueError: If elapsed_s is not finite or positive.
    """

    # Validate experiment duration
    if not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError(
            "elapsed_s must be finite and positive"
        )

    # Count all requests
    total = len(results)

    # Filter successful requests
    successful = [
        r for r in results
        if r.success
    ]

    count = len(successful)

    # Collect available output token counts
    known_tokens = [
        r.output_tokens for r in successful
        if r.output_tokens is not None
    ]

    # Calculate output token throughput
    token_rate = None

    if total > 0 and len(known_tokens) == count:
        token_rate = sum(known_tokens) / elapsed_s

    # Build the final summary
    return RequestSummary(
        total_requests=total,
        successful_requests=count,
        failed_requests=total - count,

        elapsed_s=elapsed_s,

        success_rate=(
            count / total if total else None
        ),

        requests_per_second=(
            count / elapsed_s if total else None
        ),

        output_tokens_per_second=token_rate,

        ttft=summarize_distribution(
            [r.timing.ttft_ms for r in successful]
        ),

        tpot=summarize_distribution(
            [r.timing.tpot_ms for r in successful]
        ),

        client_duration=summarize_distribution(
            [r.timing.client_duration_ms for r in successful]
        ),
    )