from unittest.mock import patch

import pytest

from llm_bench.monitoring.nvidia import (
    FIELDS,
    collect_gpu_samples,
    parse_gpu_csv,
)

def test_parse_gpu_csv():

    text = (
        "2026/12/08 09:11:59.362, 0, 8188, 2138, 5819, 9, 60, 19.23, 2100, 7001\n"
        "2026/12/08 09:11:59.362, 1, 8192, 0, 8192, 0, 42, [N/A], 300, 405\n"
    )

    a, b = parse_gpu_csv(text)

    assert a.gpu_index == 0
    assert a.power_w == 19.23
    assert a.memory_used_mib == 2138

    assert b.gpu_index == 1
    assert b.memory_usage_pct == 0
    assert b.power_w is None


def test_unavailable_and_malformed_metrics_are_missing():
    [sample] = parse_gpu_csv(
        "2026/12/08 09:11:59.362, 0, 8192, n/a, [Unknown Error], bad, 0, nan, -, 405"
    )
    assert sample.gpu_index == 0
    assert sample.memory_total_mib == 8192
    assert sample.memory_used_mib is None
    assert sample.memory_free_mib is None
    assert sample.utilization_pct is None
    assert sample.temperature_c == 0
    assert sample.power_w is None
    assert sample.graphics_clock_mhz is None
    assert sample.memory_clock_mhz == 405


def test_bad_column_count():

    with pytest.raises(ValueError, match="Expected 10 fields"):
        parse_gpu_csv("2026/12/08 09:11:59.362, 0, 8188")



def test_collect_gpu_samples():

    with patch("subprocess.run") as run:

        run.return_value.stdout = (
            "2026/12/08 09:11:59.362, 0, 8188, 2138, "
            "5819, 9, 60, 19.23, 2100, 7001\n"
        )

        samples = collect_gpu_samples(timeout_s=5)

    run.assert_called_once_with(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(FIELDS),
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )

    assert len(samples) == 1
    assert samples[0].power_w == 19.23
