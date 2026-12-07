import pytest

from llm_bench import stats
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