import pytest

from llm_bench.monitoring.models import GPUSample


@pytest.mark.parametrize(
    "used, total, expected",
    [
        (2048, 8192, 25.0),
        (0, 8192, 0.0),
        (None, 8192, None),
        (2048, None, None),
        (2048, 0, None),
    ],
)
def test_memory_usage(used, total, expected):

    sample = GPUSample(
        timestamp="2026/12/08 09:11:59.362",
        gpu_index=0,
        memory_used_mib=used,
        memory_total_mib=total,
    )

    assert sample.memory_usage_pct == expected