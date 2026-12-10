import math
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class Timing:
    """Client-side timing metrics for a single inference request."""

    ttft_ms: float | None
    tpot_ms: float | None
    client_duration_ms: float


@dataclass(frozen=True, kw_only=True)
class InterTokenLatency:
    """Intervals between consecutive non-empty text chunks."""

    count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    max_ms: float | None = None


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


def measure_timing(
    text_times_ms: list[float],
    end_ms: float,
    output_tokens: int | None,
) -> Timing:
    """
    Calculate client-side inference timing metrics.

    Args:
        text_times_ms: Arrival times of non-empty text chunks
            in milliseconds relative to request start.
        end_ms: Request completion time in milliseconds
            relative to request start.
        output_tokens: Actual output token count reported
            by the inference server.

    Returns:
        Timing containing estimated TTFT, estimated TPOT,
        and total client duration.
        Unavailable metrics are represented by None.
    """

    # Time to first non-empty text chunk
    ttft_ms = text_times_ms[0] if text_times_ms else None

    # Average time per output token
    tpot_ms = None

    if (
        len(text_times_ms) >= 2
        and output_tokens is not None
        and output_tokens > 1
    ):
        span_ms = text_times_ms[-1] - text_times_ms[0]
        tpot_ms = span_ms / (output_tokens - 1)

    return Timing(
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        client_duration_ms=end_ms,
    )


def inter_token_latency(
    text_times_ms: list[float],
) -> InterTokenLatency:
    """
    Calculate the gaps between consecutive text chunks.

    A chunk may carry several tokens, so these intervals describe how
    evenly the stream arrived rather than the cost of one token. TPOT
    remains the per-token average and is reported separately.

    Args:
        text_times_ms: Arrival times of non-empty text chunks
            in milliseconds relative to request start.

    Returns:
        InterTokenLatency with the median, 95th percentile and maximum
        observed gap. Fewer than two chunks yields no observations.
    """

    intervals = [
        later - earlier
        for earlier, later in zip(
            text_times_ms,
            text_times_ms[1:],
        )
    ]

    if not intervals:

        return InterTokenLatency(count=0)

    return InterTokenLatency(
        count=len(intervals),
        p50_ms=median(intervals),
        p95_ms=percentile(intervals, 95),
        max_ms=max(intervals),
    )
