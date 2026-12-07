import math
from dataclasses import dataclass
from statistics import mean, median, stdev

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