from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

from .stats import RequestSummary, summarize_requests

if TYPE_CHECKING:
    from .matrix import MatrixResult, RoundResult


@dataclass(frozen=True, kw_only=True)
class SloTargets:
    """Service objectives that separate useful work from total work."""

    ttft_ms: float
    tpot_ms: float
    success_rate: float = 0.99

    def __post_init__(self):
        """Validate the objectives."""

        for name in ("ttft_ms", "tpot_ms"):

            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0:

                raise ValueError(
                    f"{name} must be finite and positive"
                )

        if (
            not math.isfinite(self.success_rate)
            or not 0 < self.success_rate <= 1
        ):

            raise ValueError("success_rate must be in (0, 1]")


@dataclass(frozen=True, kw_only=True)
class GoodputStats:
    """Useful throughput under one set of objectives."""

    # The objectives applied, echoed so the number stays reproducible
    ttft_ms: float
    tpot_ms: float
    success_floor: float

    total_requests: int
    qualifying_requests: int
    qualifying_rate: float | None

    # Requests and tokens that actually met the objectives
    requests_per_second: MetricStats
    tokens_per_second: MetricStats

    # The success floor is a gate on the whole group, not a multiplier
    success_gate_met: bool


def meets_targets(result, slo: SloTargets) -> bool:
    """
    Whether one request is useful to the user.

    A request without a per-token interval cannot be judged against a TPOT
    objective, so it does not qualify rather than being assumed good.
    """

    if not result.success:

        return False

    ttft = result.timing.ttft_ms

    tpot = result.timing.tpot_ms

    if ttft is None or tpot is None:

        return False

    return ttft <= slo.ttft_ms and tpot <= slo.tpot_ms


def _goodput(
    rounds: list[RoundResult],
    slo: SloTargets,
    success_rate: float | None,
) -> GoodputStats:
    """Compute useful throughput for one concurrency level."""

    request_rates: list[float] = []

    token_rates: list[float | None] = []

    qualifying = 0

    total = 0

    for round_ in rounds:

        results = round_.formal.results

        elapsed = round_.formal.elapsed_s

        useful = [
            result for result in results
            if meets_targets(result, slo)
        ]

        qualifying += len(useful)

        total += len(results)

        request_rates.append(len(useful) / elapsed)

        # A token rate needs every useful request to report its count
        counts = [result.output_tokens for result in useful]

        token_rates.append(
            sum(counts) / elapsed
            if all(count is not None for count in counts)
            else None
        )

    return GoodputStats(
        ttft_ms=slo.ttft_ms,
        tpot_ms=slo.tpot_ms,
        success_floor=slo.success_rate,
        total_requests=total,
        qualifying_requests=qualifying,
        qualifying_rate=(
            qualifying / total if total else None
        ),
        requests_per_second=_stats(request_rates),
        tokens_per_second=_stats(token_rates),
        success_gate_met=(
            success_rate is not None
            and success_rate >= slo.success_rate
        ),
    )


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

    # Present only when objectives were configured for the sweep
    goodput: GoodputStats | None = None


@dataclass(frozen=True, kw_only=True)
class MatrixSummary:
    """Aggregate view of a whole sweep."""

    name: str
    model: str
    provider: str
    deployment: str
    server_parallel: int | None = None

    rounds: int
    total_requests: int
    successful_requests: int

    groups: list[GroupSummary]

    # Objectives echoed at the top level, None when none were configured
    slo: SloTargets | None = None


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

    slo = getattr(result.config, "slo", None)

    for level in levels:

        summaries: list[RequestSummary] = [
            summary for concurrency, summary in rows
            if concurrency == level
        ]

        round_results = [
            round_ for round_ in result.rounds
            if round_.round.concurrency == level
        ]

        total = sum(s.total_requests for s in summaries)

        successful = sum(s.successful_requests for s in summaries)

        success_rate = (
            successful / total if total else None
        )

        groups.append(
            GroupSummary(
                concurrency=level,
                rounds=len(summaries),
                total_requests=total,
                successful_requests=successful,
                failed_requests=total - successful,
                success_rate=success_rate,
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
                goodput=(
                    _goodput(
                        round_results,
                        slo,
                        success_rate,
                    )
                    if slo is not None
                    else None
                ),
            )
        )

    return MatrixSummary(
        name=result.config.name,
        model=result.config.model,
        provider=result.config.provider,
        deployment=result.config.deployment,
        server_parallel=getattr(
            result.config,
            "server_parallel",
            None,
        ),
        rounds=len(result.rounds),
        total_requests=sum(g.total_requests for g in groups),
        successful_requests=sum(
            g.successful_requests for g in groups
        ),
        groups=groups,
        slo=slo,
    )
