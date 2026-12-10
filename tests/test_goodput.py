import asyncio
import json

import httpx
import pytest

from llm_bench.aggregate import SloTargets, meets_targets, summarize_matrix
from llm_bench.client import RequestResult
from llm_bench.matrix import (
    MatrixConfig,
    MatrixResult,
    Round,
    RoundResult,
)
from llm_bench.metrics import measure_timing
from llm_bench.runner import BatchResult
from llm_bench.storage import save_matrix


SLO = SloTargets(ttft_ms=1000.0, tpot_ms=50.0)


def request(ttft=50.0, duration=2000.0, tokens=100, failed=False):

    if failed:

        return RequestResult(
            model="demo",
            timing=measure_timing([], duration, None),
            error_type="timeout",
        )

    # Two text blocks give a TPOT; the gap sets it
    start = ttft

    end = ttft + (tokens - 1) * 20.0

    return RequestResult(
        model="demo",
        timing=measure_timing([start, end], duration, tokens),
        output_tokens=tokens,
    )


def make_round(index, concurrency, results, elapsed_s=10.0, repeat=0):

    return RoundResult(
        round=Round(index=index, repeat=repeat, concurrency=concurrency),
        started_at="s",
        ended_at="e",
        formal=BatchResult(results=results, elapsed_s=elapsed_s),
        gpu_samples=[],
    )


def make_result(rounds, concurrency=(1,), slo=SLO):

    return MatrixResult(
        config=MatrixConfig(
            name="demo",
            model="demo-model",
            prompt="hello",
            concurrency=concurrency,
            repeats=max(r.round.repeat for r in rounds) + 1,
            requests_per_round=max(concurrency),
            slo=slo,
        ),
        rounds=rounds,
        started_at="s",
        ended_at="e",
    )


def test_qualifying_request_is_its_own_token_rate():

    # TTFT 50 ms, TPOT 20 ms/token: comfortably inside the objectives
    rounds = [make_round(0, 1, [request()])]

    group = summarize_matrix(make_result(rounds)).groups[0]

    goodput = group.goodput

    assert goodput.qualifying_requests == 1

    assert goodput.qualifying_rate == 1.0

    assert goodput.success_gate_met is True

    # 100 tokens over 10 s
    assert goodput.tokens_per_second.median == pytest.approx(10.0)

    assert goodput.tokens_per_second.median == pytest.approx(
        group.output_tokens_per_second.median
    )


def test_slow_requests_do_not_count():

    slow = [
        request(ttft=9000.0, duration=21000.0)
        for _ in range(6)
    ]

    rounds = [make_round(0, 2, slow, elapsed_s=36.0)]

    group = summarize_matrix(make_result(rounds, concurrency=(2,))).groups[0]

    assert group.success_rate == 1.0

    assert group.goodput.qualifying_requests == 0

    assert group.goodput.qualifying_rate == 0.0

    # Zero useful work is a real zero, not a missing value
    assert group.goodput.tokens_per_second.median == 0.0

    # Raw throughput stays high, which is the whole point
    assert group.output_tokens_per_second.median > 0


def test_partial_qualification():

    # The first request starts immediately, the rest queue
    results = [request()] + [
        request(ttft=9000.0, duration=21000.0)
        for _ in range(5)
    ]

    round_ = make_round(0, 2, results, elapsed_s=36.0)

    group = summarize_matrix(
        make_result([round_], concurrency=(2,))
    ).groups[0]

    assert group.goodput.qualifying_rate == pytest.approx(1 / 6)

    # One useful request of 100 tokens over 36 s
    assert group.goodput.tokens_per_second.median == pytest.approx(
        100 / 36.0
    )


def test_request_without_tpot_cannot_qualify():

    single_chunk = RequestResult(
        model="demo",
        timing=measure_timing([50.0], 2000.0, 100),
        output_tokens=100,
    )

    assert not meets_targets(single_chunk, SLO)

    group = summarize_matrix(
        make_result([make_round(0, 1, [single_chunk])])
    ).groups[0]

    assert group.goodput.qualifying_requests == 0


def test_failed_request_never_qualifies():

    assert not meets_targets(request(failed=True), SLO)


def test_success_floor_is_a_gate():

    # Nine good requests and one failure: goodput is computed, gate fails
    results = [request() for _ in range(9)]

    results.append(request(failed=True))

    group = summarize_matrix(
        make_result([make_round(0, 1, results)])
    ).groups[0]

    assert group.success_rate == pytest.approx(0.9)

    assert group.goodput.qualifying_requests == 9

    assert group.goodput.success_gate_met is False


def test_thresholds_are_echoed():

    group = summarize_matrix(
        make_result([make_round(0, 1, [request()])])
    ).groups[0]

    assert group.goodput.ttft_ms == 1000.0

    assert group.goodput.tpot_ms == 50.0

    assert group.goodput.success_floor == 0.99


def test_no_slo_means_no_goodput():

    summary = summarize_matrix(
        make_result(
            [make_round(0, 1, [request()])],
            slo=None,
        )
    )

    assert summary.slo is None

    assert summary.groups[0].goodput is None


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"ttft_ms": 0, "tpot_ms": 50}, "ttft_ms"),
        ({"ttft_ms": 100, "tpot_ms": -1}, "tpot_ms"),
        ({"ttft_ms": 100, "tpot_ms": 50, "success_rate": 0}, "success_rate"),
        ({"ttft_ms": 100, "tpot_ms": 50, "success_rate": 1.5}, "success_rate"),
    ],
)
def test_invalid_targets(kwargs, expected):

    with pytest.raises(ValueError, match=expected):

        SloTargets(**kwargs)


def test_config_accepts_mapping_and_round_trips():

    config = MatrixConfig(
        name="demo",
        model="demo-model",
        prompt="hello",
        concurrency=(1,),
        requests_per_round=1,
        slo={"ttft_ms": 1000, "tpot_ms": 50},
    )

    assert isinstance(config.slo, SloTargets)

    data = json.loads(json.dumps({
        "name": config.name,
        "model": config.model,
        "prompt": config.prompt,
        "provider": config.provider,
        "deployment": config.deployment,
        "concurrency": list(config.concurrency),
        "repeats": config.repeats,
        "requests_per_round": config.requests_per_round,
        "warmup_per_round": config.warmup_per_round,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "timeout_s": config.timeout_s,
        "gpu_interval_s": config.gpu_interval_s,
        "rotate": config.rotate,
        "slo": {
            "ttft_ms": config.slo.ttft_ms,
            "tpot_ms": config.slo.tpot_ms,
            "success_rate": config.slo.success_rate,
        },
    }))

    assert MatrixConfig(**data) == config


def test_invalid_slo_type():

    with pytest.raises(ValueError, match="slo"):

        MatrixConfig(
            name="demo",
            model="demo-model",
            prompt="hello",
            requests_per_round=1,
            slo=[1000, 50],
        )


def test_saved_summary_carries_goodput(tmp_path, monkeypatch):

    async def fake_monitor(stop, interval_s):

        await stop.wait()

        return []

    monkeypatch.setattr(
        "llm_bench.matrix.monitor_gpu",
        fake_monitor,
    )

    stream = (
        'data: {"choices": [{"delta": {"content": "A"}}]}\n'
        'data: {"choices": [{"delta": {"content": "B"}}]}\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}],'
        ' "usage": {"prompt_tokens": 3, "completion_tokens": 2}}\n'
        'data: [DONE]\n'
    )

    def handler(request):

        return httpx.Response(200, text=stream)

    config = MatrixConfig(
        name="demo",
        model="demo-model",
        prompt="hello",
        provider="openai",
        concurrency=(1,),
        requests_per_round=1,
        warmup_per_round=0,
        slo=SLO,
    )

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(handler),
        ) as client:

            from llm_bench.matrix import run_matrix

            return await run_matrix(client, config)

    result = asyncio.run(run())

    folder = save_matrix(result, tmp_path)

    saved = json.loads(
        (folder / "summary.json").read_text(encoding="utf-8")
    )

    assert saved["slo"]["ttft_ms"] == 1000.0

    goodput = saved["groups"][0]["goodput"]

    assert goodput["qualifying_requests"] == 1

    assert goodput["ttft_ms"] == 1000.0

    assert goodput["success_gate_met"] is True
