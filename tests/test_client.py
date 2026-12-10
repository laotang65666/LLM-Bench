import asyncio
import json

import httpx
import pytest

from llm_bench import client as inference_client
from llm_bench.client import RequestResult
from llm_bench.metrics import measure_timing


def test_length_is_success():

    result = RequestResult(
        model="demo",
        timing=measure_timing([80, 120, 160], 175, 5),
        last_text_ms=160,
        text_chunks=3,
        output_tokens=5,
        cached_tokens=0,
        done_reason="length",
    )

    assert result.success
    assert result.timing.tpot_ms == 20
    assert result.cached_tokens == 0


def test_timeout_keeps_elapsed_time():

    result = RequestResult(
        model="demo",
        timing=measure_timing([], 5000, None),
        error_type="timeout",
    )
    assert not result.success
    assert result.timing.client_duration_ms == 5000
    assert result.timing.ttft_ms is None
    assert result.cached_tokens is None

class DemoStream(httpx.AsyncByteStream):

    async def __aiter__(self):

        rows = [
            {"response": "", "done": False},
            {"response": "Hello", "done": False},
            {"response": " LLM", "done": False},
            {
                "response": "-Bench",
                "done": True,
                "eval_count": 5,
                "done_reason": "stop",
            },
        ]

        for row in rows:
            yield (json.dumps(row) + "\n").encode("utf-8")

async def run_mock(handler, *, timeout_s=180):

    async with httpx.AsyncClient(
        base_url="http://test.invalid",
        transport=httpx.MockTransport(handler),
    ) as client:

        return await inference_client.run_inference(
            client,
            model="demo",
            prompt="Hi",
            max_tokens=16,
            timeout_s=timeout_s,
        )

def test_final_text():

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == "/api/generate"

        body = json.loads(request.content)

        assert body["stream"] is True

        assert body["options"]["num_predict"] == 16

        return httpx.Response(
            200,
            stream=DemoStream(),
        )

    result = asyncio.run(run_mock(handler))

    assert result.success

    assert result.text_chunks == 3

    assert result.output_tokens == 5

    assert result.done_reason == "stop"

def test_http_500():

    def handler(request):

        return httpx.Response(
            500,
            json={"error": "mock failure"},
        )

    result = asyncio.run(run_mock(handler))

    assert not result.success

    assert result.error_type == "http_error"

    assert result.timing.ttft_ms is None

class TimedStream(httpx.AsyncByteStream):

    def __init__(self, rows):
        self.rows = rows
        self.now_ms = 0

    async def __aiter__(self):

        for ms, row in self.rows:

            self.now_ms = ms

            yield (json.dumps(row) + "\n").encode("utf-8")


def run_timed(monkeypatch, rows):

    stream = TimedStream(rows)

    monkeypatch.setattr(
        inference_client,
        "perf_counter",
        lambda: stream.now_ms / 1000,
    )

    def handler(request):
        return httpx.Response(
            200,
            stream=stream,
        )

    return asyncio.run(run_mock(handler))

def test_stream_timing(monkeypatch):

    result = run_timed(monkeypatch, [
        (30, {"response": "", "done": False}),
        (80, {"response": "A", "done": False}),
        (120, {"response": "B", "done": False}),
        (160, {"response": "C", "done": False}),
        (175, {"done": True, "eval_count": 5}),
    ])

    assert result.success

    assert result.text_chunks == 3

    assert result.timing.ttft_ms == 80

    assert result.last_text_ms == 160

    assert result.timing.tpot_ms == 20

    assert result.timing.client_duration_ms == 175

def test_incomplete_stream(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, {"response": "A", "done": False}),
        (120, {"response": "B", "done": False}),
    ])

    assert not result.success

    assert result.error_type == "incomplete_stream"

    assert result.text_chunks == 2

    assert result.timing.ttft_ms == 80

    assert result.timing.tpot_ms is None

    assert result.timing.client_duration_ms == 120

@pytest.mark.parametrize(
    "exc_type, expected",
    [
        (httpx.ReadTimeout, "timeout"),
        (httpx.ConnectError, "network_error"),
    ],
)
def test_transport_error(exc_type, expected):

    def handler(request):
        raise exc_type("mock failure", request=request)

    result = asyncio.run(run_mock(handler))

    assert not result.success
    assert result.error_type == expected
    assert result.timing.ttft_ms is None

@pytest.mark.parametrize(
    "body, expected",
    [
        ("not-json", "invalid_response"),
        ('{"error":"model failed"}', "stream_error"),
        ('{"response":"","done":true}', "empty_response"),
    ],
)
def test_bad_response(body, expected):

    def handler(request):
        return httpx.Response(200, text=body + "\n")

    result = asyncio.run(run_mock(handler))

    assert not result.success
    assert result.error_type == expected
    assert result.text_chunks == 0
    assert result.timing.ttft_ms is None


def test_total_timeout():

    async def handler(request):

        await asyncio.sleep(0.2)

        return httpx.Response(
            200,
            stream=DemoStream(),
        )

    result = asyncio.run(
        run_mock(handler, timeout_s=0.02)
    )

    assert not result.success
    assert result.error_type == "timeout"
    assert result.timing.ttft_ms is None


@pytest.mark.parametrize("cached", [None, 0, 41])
def test_cached_tokens(monkeypatch, cached):

    final = {
        "done": True,
        "eval_count": 5,
        "prompt_eval_count": 42,
    }

    if cached is not None:
        final["prompt_eval_cached_count"] = cached

    result = run_timed(monkeypatch, [
        (80, {"response": "A", "done": False}),
        (120, final),
    ])

    assert result.success

    assert result.cached_tokens == cached

    assert result.timing.tpot_ms is None

def test_import_is_quiet(tmp_path):
    import subprocess
    import sys

    check = """
from unittest.mock import patch
with patch("socket.socket.connect") as connect:
    import llm_bench.client
    connect.assert_not_called()
"""

    proc = subprocess.run(
        [sys.executable, "-B", "-c", check],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == proc.stderr == ""
    assert not list(tmp_path.iterdir())
def test_itl_from_stream(monkeypatch):

    result = run_timed(monkeypatch, [
        (30, {"response": "", "done": False}),
        (80, {"response": "A", "done": False}),
        (140, {"response": "B", "done": False}),
        (180, {"response": "C", "done": True, "eval_count": 5}),
    ])

    # Gaps between non-empty chunks are 60 and 40 ms
    assert result.itl_p50_ms == 50

    assert result.itl_p95_ms == 60

    assert result.itl_max_ms == 60

    # TPOT still uses the server token count, not the chunk count
    assert result.timing.tpot_ms == 25


def test_itl_missing_with_one_chunk(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, {"response": "A", "done": True, "eval_count": 1}),
    ])

    assert result.success

    assert result.itl_p50_ms is None

    assert result.itl_max_ms is None
