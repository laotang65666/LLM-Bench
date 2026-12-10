from llm_bench.aggregate import summarize_matrix
from llm_bench.client import RequestResult
from llm_bench.matrix import (
    MatrixConfig,
    MatrixResult,
    Round,
    RoundResult,
)
from llm_bench.metrics import measure_timing
from llm_bench.runner import BatchResult

import pytest


def make_request(tokens=100, elapsed_ms=1000.0, itl=None):

    return RequestResult(
        model="demo",
        timing=measure_timing(
            [100.0, elapsed_ms - 100.0],
            elapsed_ms,
            tokens,
        ),
        output_tokens=tokens,
        itl_p50_ms=itl,
        itl_p95_ms=itl,
        itl_max_ms=itl,
    )


def make_failed(elapsed_ms=1000.0):

    return RequestResult(
        model="demo",
        timing=measure_timing([], elapsed_ms, None),
        error_type="timeout",
    )


def make_round(
    index,
    concurrency,
    repeat=0,
    elapsed_s=1.0,
    tokens=100,
    failures=0,
    itl=None,
):

    results = [make_request(tokens, elapsed_s * 1000, itl)]

    results += [
        make_failed(elapsed_s * 1000) for _ in range(failures)
    ]

    return RoundResult(
        round=Round(
            index=index,
            repeat=repeat,
            concurrency=concurrency,
        ),
        started_at="s",
        ended_at="e",
        formal=BatchResult(
            results=results,
            elapsed_s=elapsed_s,
        ),
        gpu_samples=[],
    )


def make_result(rounds, concurrency=(1,)):

    return MatrixResult(
        config=MatrixConfig(
            name="demo",
            model="demo-model",
            prompt="hello",
            concurrency=concurrency,
            repeats=max(r.round.repeat for r in rounds) + 1,
            requests_per_round=max(concurrency),
        ),
        rounds=rounds,
        started_at="s",
        ended_at="e",
    )


def test_median_across_repeats():

    # One 100 token request per round, so token rate is 100/elapsed
    rounds = [
        make_round(0, 1, repeat=0, elapsed_s=1.0, itl=10),
        make_round(1, 1, repeat=1, elapsed_s=0.5, itl=20),
        make_round(2, 1, repeat=2, elapsed_s=1 / 3, itl=30),
    ]

    summary = summarize_matrix(make_result(rounds))

    group = summary.groups[0]

    # Chunk intervals are aggregated like every other round metric
    assert group.itl_p95_ms.count == 3

    assert group.itl_p95_ms.median == pytest.approx(20)

    assert group.rounds == 3

    assert group.total_requests == 3

    assert group.output_tokens_per_second.count == 3

    assert group.output_tokens_per_second.median == pytest.approx(200)

    assert group.output_tokens_per_second.min == pytest.approx(100)

    assert group.output_tokens_per_second.max == pytest.approx(300)

    # Requests per second follows the same round durations
    assert group.requests_per_second.median == pytest.approx(2)


def test_failures_stay_visible():

    rounds = [
        make_round(0, 1, repeat=0),
        make_round(1, 1, repeat=1, failures=1),
    ]

    summary = summarize_matrix(make_result(rounds))

    group = summary.groups[0]

    assert group.total_requests == 3

    assert group.successful_requests == 2

    assert group.failed_requests == 1

    # Pooled rate, not the median of per-round rates
    assert group.success_rate == pytest.approx(2 / 3)


def test_missing_token_count_is_ignored():

    rounds = [
        make_round(0, 1, repeat=0, elapsed_s=1.0),
        make_round(1, 1, repeat=1, elapsed_s=1.0, tokens=None),
    ]

    summary = summarize_matrix(make_result(rounds))

    stats = summary.groups[0].output_tokens_per_second

    # The round without usage data contributes no observation
    assert stats.count == 1

    assert stats.median == 100


def test_groups_follow_configured_order():

    rounds = [
        make_round(0, 2, repeat=0),
        make_round(1, 1, repeat=0),
    ]

    summary = summarize_matrix(
        make_result(rounds, concurrency=(2, 1))
    )

    assert [g.concurrency for g in summary.groups] == [2, 1]


def test_unused_levels_are_skipped():

    rounds = [make_round(0, 1, repeat=0)]

    summary = summarize_matrix(
        make_result(rounds, concurrency=(1, 8))
    )

    # No round ran at level 8, so it must not appear as an empty group
    assert [g.concurrency for g in summary.groups] == [1]


def test_metric_without_observations():

    # A single text block cannot produce a per-token interval
    single = RequestResult(
        model="demo",
        timing=measure_timing([200.0], 1000.0, 100),
        output_tokens=100,
    )

    result = MatrixResult(
        config=MatrixConfig(
            name="demo",
            model="demo-model",
            prompt="hello",
            concurrency=(1,),
            requests_per_round=1,
        ),
        rounds=[
            RoundResult(
                round=Round(index=0, repeat=0, concurrency=1),
                started_at="s",
                ended_at="e",
                formal=BatchResult(
                    results=[single],
                    elapsed_s=1.0,
                ),
                gpu_samples=[],
            )
        ],
        started_at="s",
        ended_at="e",
    )

    group = summarize_matrix(result).groups[0]

    assert group.tpot_mean_ms.count == 0

    assert group.tpot_mean_ms.median is None

    # TTFT remains available from the same request
    assert group.ttft_mean_ms.count == 1

    assert group.ttft_mean_ms.median == 200

def test_latency_median_differs_from_mean_on_skew():
    """A skewed round must report its median, not its mean."""

    durations = [1.0, 1.0, 100.0]

    results = [
        RequestResult(
            model="demo",
            timing=measure_timing([0.4, end - 0.4], end, 1),
            output_tokens=1,
            itl_p50_ms=1.0,
        )
        for end in durations
    ]

    result = MatrixResult(
        config=MatrixConfig(
            name="demo",
            model="demo-model",
            prompt="hello",
            concurrency=(1,),
            requests_per_round=3,
        ),
        rounds=[
            RoundResult(
                round=Round(index=0, repeat=0, concurrency=1),
                started_at="s",
                ended_at="e",
                formal=BatchResult(results=results, elapsed_s=0.1),
                gpu_samples=[],
            )
        ],
        started_at="s",
        ended_at="e",
    )

    group = summarize_matrix(result).groups[0]

    assert group.latency_mean_ms.median == 34.0

    assert group.latency_median_ms.median == 1.0

    assert group.latency_p95_ms.median == 100.0
