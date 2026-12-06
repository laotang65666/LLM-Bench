from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    """Client-side timing metrics for a single inference request."""

    ttft_ms: float | None
    tpot_ms: float | None
    client_duration_ms: float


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