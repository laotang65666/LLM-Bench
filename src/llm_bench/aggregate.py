from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

from .stats import RequestSummary, summarize_requests

if TYPE_CHECKING:
    from .matrix import MatrixResult


@dataclass(frozen=True, kw_only=True)
class MetricStats:
    """Distribution of one round-level metric across repeats."""

    count: int
    median: float | None = None
    min: float | None = None
    max: float | None = None


@dataclass(frozen=True, kw_only=True)
class GroupSummary:
    """Aggregate view of every round sharing one concurrency level."""

    concurrency: int

    rounds: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    success_rate: float | None

    output_tokens_per_second: MetricStats
    requests_per_second: MetricStats

    ttft_mean_ms: MetricStats
    tpot_mean_ms: MetricStats

    # Interval between text chunks, taken from each round's request-level p95
    itl_p95_ms: MetricStats

    latency_median_ms: MetricStats
    latency_mean_ms: MetricStats
    latency_p95_ms: MetricStats


@dataclass(frozen=True, kw_only=True)
class MatrixSummary:
    """Aggregate view of a whole sweep."""

    name: str
    model: str
    provider: str
    deployment: str

    rounds: int
    total_requests: int
    successful_requests: int

    groups: list[GroupSummary]


def _stats(values: list[float | None]) -> MetricStats:
    """Summarize round-level values, ignoring unavailable observations."""

    valid = [
        value for value in values
        if value is not None
    ]

    if not valid:
        return MetricStats(count=0)

    return MetricStats(
        count=len(valid),
        median=median(valid),
        min=min(valid),
        max=max(valid),
    )


def summarize_matrix(result: MatrixResult) -> MatrixSummary:
    """
    Aggregate a sweep by concurrency level.

    Each round contributes one value per metric, so the reported median is
    the median of rounds rather than of individual requests. Rounds with a
    failed request still contribute their own metrics, and the pooled
    success rate keeps the failures visible.
    """

    # Summarize every round individually first
    rows = [
        (
            round_.round.concurrency,
            summarize_requests(
                round_.formal.results,
                round_.formal.elapsed_s,
            ),
        )
        for round_ in result.rounds
    ]

    # Preserve the configured order of concurrency levels
    levels = [
        level for level in result.config.concurrency
        if any(level == row[0] for row in rows)
    ]

    groups = []

    for level in levels:

        summaries: list[RequestSummary] = [
            summary for concurrency, summary in rows
            if concurrency == level
        ]

        total = sum(s.total_requests for s in summaries)

        successful = sum(s.successful_requests for s in summaries)

        groups.append(
            GroupSummary(
                concurrency=level,
                rounds=len(summaries),
                total_requests=total,
                successful_requests=successful,
                failed_requests=total - successful,
                success_rate=(
                    successful / total if total else None
                ),
                output_tokens_per_second=_stats([
                    s.output_tokens_per_second
                    for s in summaries
                ]),
                requests_per_second=_stats([
                    s.requests_per_second
                    for s in summaries
                ]),
                ttft_mean_ms=_stats([
                    s.ttft.mean for s in summaries
                ]),
                tpot_mean_ms=_stats([
                    s.tpot.mean for s in summaries
                ]),
                itl_p95_ms=_stats([
                    s.itl_p95.mean for s in summaries
                ]),
                latency_median_ms=_stats([
                    s.client_duration.median
                    for s in summaries
                ]),
                latency_mean_ms=_stats([
                    s.client_duration.mean
                    for s in summaries
                ]),
                latency_p95_ms=_stats([
                    s.client_duration.p95
                    for s in summaries
                ]),
            )
        )

    return MatrixSummary(
        name=result.config.name,
        model=result.config.model,
        provider=result.config.provider,
        deployment=result.config.deployment,
        rounds=len(result.rounds),
        total_requests=sum(g.total_requests for g in groups),
        successful_requests=sum(
            g.successful_requests for g in groups
        ),
        groups=groups,
    )
