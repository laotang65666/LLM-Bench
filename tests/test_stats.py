import pytest

from llm_bench import stats
from llm_bench.client import RequestResult
from llm_bench.metrics import Timing
from llm_bench.stats import percentile
@pytest.mark.parametrize(
    "p, expected",
    [
        (50, 100),
        (95, 400),
        (99, 2000),
    ],
)
def test_server_b(p, expected):

    values = [100] * 94 + [400] * 4 + [2000] * 2

    assert percentile(values, p) == expected


def test_nearest_rank_on_unsorted_values():

    values = [40, 10, 30, 20]

    assert percentile(values, 50) == 20

    assert percentile(values, 100) == 40

    assert values == [40, 10, 30, 20]


def test_empty_sample():

    assert percentile([], 95) is None


@pytest.mark.parametrize("p", [-1, 0, 101])
def test_invalid_percentile(p):

    with pytest.raises(ValueError):
        percentile([10, 20], p)


def test_distribution_normal():

    values = [40, 10, 30, 20]

    result = stats.summarize_distribution(values)

    assert result.count == 4
    assert result.mean == 25
    assert result.median == 25
    assert result.std == pytest.approx(12.90994449)
    assert result.min == 10
    assert result.max == 40
    assert result.p95 == 40
    assert result.p99 == 40

    assert values == [40, 10, 30, 20]


def test_distribution_ignores_none():

    values = [0, None, 10, None, 20]

    result = stats.summarize_distribution(values)

    assert result.count == 3
    assert result.mean == 10
    assert result.median == 10
    assert result.std == 10
    assert result.min == 0
    assert result.max == 20


def test_distribution_single_value():

    result = stats.summarize_distribution([100])

    assert result.count == 1
    assert result.mean == 100
    assert result.median == 100
    assert result.std is None
    assert result.min == 100
    assert result.max == 100
    assert result.p95 == 100
    assert result.p99 == 100


def test_distribution_all_zero():

    result = stats.summarize_distribution([0, 0])

    assert result.count == 2
    assert result.mean == 0
    assert result.median == 0
    assert result.std == 0
    assert result.p95 == 0
    assert result.p99 == 0


@pytest.mark.parametrize(
    "values",
    [
        [],
        [None, None],
    ],
)
def test_distribution_empty(values):

    result = stats.summarize_distribution(values)

    assert result.count == 0
    assert result.mean is None
    assert result.median is None
    assert result.std is None
    assert result.min is None
    assert result.max is None
    assert result.p95 is None
    assert result.p99 is None


def test_distribution_tail_latency():

    values = [100] * 94 + [400] * 4 + [2000] * 2

    result = stats.summarize_distribution(values)

    assert result.count == 100
    assert result.mean == 150
    assert result.median == 100
    assert result.p95 == 400
    assert result.p99 == 2000



def test_summarize_requests_mixed():

    results = [
        RequestResult(
            model="demo",
            timing=Timing(
                ttft_ms=100,
                tpot_ms=20,
                client_duration_ms=2100,
            ),
            output_tokens=100,
        ),

        RequestResult(
            model="demo",
            timing=Timing(
                ttft_ms=200,
                tpot_ms=30,
                client_duration_ms=4700,
            ),
            output_tokens=150,
        ),

        RequestResult(
            model="demo",
            timing=Timing(
                ttft_ms=900,
                tpot_ms=None,
                client_duration_ms=5000,
            ),
            error_type="timeout",
        ),
    ]

    summary = stats.summarize_requests(
        results=results,
        elapsed_s=5.0,
    )

    # Request counts
    assert summary.total_requests == 3
    assert summary.successful_requests == 2
    assert summary.failed_requests == 1

    # Success rate
    assert summary.success_rate == pytest.approx(2 / 3)

    # Throughput
    assert summary.requests_per_second == pytest.approx(0.4)

    assert summary.output_tokens_per_second == pytest.approx(50)

    # TTFT distribution
    assert summary.ttft.count == 2
    assert summary.ttft.mean == 150

    # TPOT distribution
    assert summary.tpot.count == 2
    assert summary.tpot.mean == 25

    # Client duration distribution
    assert summary.client_duration.count == 2
    assert summary.client_duration.mean == 3400


def test_summarize_requests_missing_tokens():

    results = [
        RequestResult(
            model="demo",
            timing=Timing(
                ttft_ms=80,
                tpot_ms=None,
                client_duration_ms=300,
            ),
            output_tokens=None,
        ),
    ]

    summary = stats.summarize_requests(
        results=results,
        elapsed_s=1.0,
    )

    assert summary.total_requests == 1
    assert summary.successful_requests == 1
    assert summary.failed_requests == 0

    assert summary.success_rate == 1.0

    assert summary.requests_per_second == 1.0

    assert summary.output_tokens_per_second is None

    assert summary.ttft.count == 1

    assert summary.tpot.count == 0
    assert summary.tpot.mean is None

def test_summarize_requests_empty():

    summary = stats.summarize_requests(
        results=[],
        elapsed_s=1.0,
    )

    assert summary.total_requests == 0
    assert summary.successful_requests == 0
    assert summary.failed_requests == 0

    assert summary.success_rate is None

    assert summary.requests_per_second is None

    assert summary.output_tokens_per_second is None

    assert summary.ttft.count == 0

def test_summarize_requests_all_failed():

    results = [
        RequestResult(
            model="demo",
            timing=Timing(900, None, 5000),
            error_type="timeout",
        ),

        RequestResult(
            model="demo",
            timing=Timing(None, None, 100),
            error_type="http_error",
        ),
    ]

    summary = stats.summarize_requests(
        results=results,
        elapsed_s=5.0,
    )

    assert summary.total_requests == 2
    assert summary.successful_requests == 0
    assert summary.failed_requests == 2

    assert summary.success_rate == 0.0

    assert summary.requests_per_second == 0.0

    assert summary.output_tokens_per_second == 0.0

    assert summary.ttft.count == 0
    assert summary.tpot.count == 0
    assert summary.client_duration.count == 0

@pytest.mark.parametrize(
    "elapsed_s",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_summarize_requests_invalid_elapsed(elapsed_s):

    result = RequestResult(
        model="demo",
        timing=Timing(80, 20, 300),
        output_tokens=10,
    )

    with pytest.raises(ValueError):

        stats.summarize_requests(
            results=[result],
            elapsed_s=elapsed_s,
        )


def test_summarize_requests_partial_tokens():

    results = [
        RequestResult(
            model="demo",
            timing=Timing(80, 20, 300),
            output_tokens=10,
        ),

        RequestResult(
            model="demo",
            timing=Timing(90, None, 400),
            output_tokens=None,
        ),
    ]

    summary = stats.summarize_requests(
        results=results,
        elapsed_s=1.0,
    )

    assert summary.requests_per_second == 2.0

    assert summary.output_tokens_per_second is None

    assert summary.ttft.count == 2

    assert summary.tpot.count == 1