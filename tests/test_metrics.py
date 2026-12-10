from llm_bench.metrics import (
    inter_token_latency,
    measure_timing,
)


def test_three_chunks_five_tokens():
    timing = measure_timing(
        text_times_ms=[80, 120, 160],
        end_ms=175,
        output_tokens=5,
    )

    assert timing.ttft_ms == 80
    assert timing.tpot_ms == 20
    assert timing.client_duration_ms == 175


def test_missing_timing_data():
    assert measure_timing([80], 175, 5).tpot_ms is None

    assert measure_timing([80, 160], 175, None).tpot_ms is None

    assert measure_timing([80, 160], 175, 1).tpot_ms is None

    assert measure_timing([], 175, None).ttft_ms is None

def test_ollama_stream_timing():
    # RTX 4060 Laptop / Qwen2.5-7B-Instruct Q4_K_M
    # 2026-12-06 Ollama cold start experiment

    first_ms = 5507.96
    stream_ms = 5379.3
    last_ms = first_ms + stream_ms

    timing = measure_timing(
        text_times_ms=[first_ms, last_ms],
        end_ms=10889.8,
        output_tokens=256,
    )

    assert round(timing.tpot_ms, 2) == 21.10

def test_zero_is_valid():
    timing = measure_timing(
        text_times_ms=[0.0, 0.0],
        end_ms=2.0,
        output_tokens=2,
    )

    assert timing.ttft_ms == 0.0
    assert timing.tpot_ms == 0.0
def test_itl_even_chunks():
    gaps = inter_token_latency([80, 120, 160])

    assert gaps.count == 2
    assert gaps.p50_ms == 40
    assert gaps.p95_ms == 40
    assert gaps.max_ms == 40


def test_itl_uneven_chunks():
    # Gaps are 10, 40 and 1 ms
    gaps = inter_token_latency([0, 10, 50, 51])

    assert gaps.count == 3
    assert gaps.p50_ms == 10
    assert gaps.p95_ms == 40
    assert gaps.max_ms == 40


def test_itl_single_chunk_has_no_interval():
    gaps = inter_token_latency([80])

    assert gaps.count == 0
    assert gaps.p50_ms is None
    assert gaps.p95_ms is None
    assert gaps.max_ms is None


def test_itl_empty_stream():
    gaps = inter_token_latency([])

    assert gaps.count == 0
    assert gaps.max_ms is None


def test_itl_p95_is_not_the_mean():
    # One stalled gap dominates the tail but not the median
    gaps = inter_token_latency([0, 1, 2, 3, 4, 100])

    assert gaps.count == 5
    assert gaps.p50_ms == 1
    assert gaps.p95_ms == 96
