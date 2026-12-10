import asyncio
import json

import httpx
import pytest

from llm_bench import client as inference_client
from llm_bench.client import completions_path


class SSEStream(httpx.AsyncByteStream):
    """Replay prepared SSE lines on a controllable clock."""

    def __init__(self, events):
        self.events = events
        self.now_ms = 0

    async def __aiter__(self):

        for ms, line in self.events:

            self.now_ms = ms

            yield (line + "\n").encode("utf-8")


def sse(payload) -> str:
    """Encode one data frame the way vLLM and OpenAI servers do."""

    return "data: " + json.dumps(payload)


def text_frame(text):
    return {
        "choices": [
            {
                "index": 0,
                "delta": {"content": text},
                "finish_reason": None,
            }
        ]
    }


def finish_frame(reason, usage=None):
    payload = {
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": reason,
            }
        ]
    }

    if usage is not None:
        payload["usage"] = usage

    return payload


def usage_frame(usage):
    """Usage-only chunk, sent after the finish_reason chunk."""

    return {"choices": [], "usage": usage}


def run_mock(handler, *, timeout_s=180, base_url="http://test.invalid"):

    async def run():

        async with httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
        ) as client:

            return await inference_client.run_inference(
                client,
                model="demo",
                prompt="Hi",
                provider="openai",
                max_tokens=16,
                timeout_s=timeout_s,
            )

    return asyncio.run(run())


def run_timed(monkeypatch, events, base_url="http://test.invalid"):

    stream = SSEStream(events)

    monkeypatch.setattr(
        inference_client,
        "perf_counter",
        lambda: stream.now_ms / 1000,
    )

    def handler(request):
        return httpx.Response(200, stream=stream)

    return run_mock(handler, base_url=base_url)


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("http://host:8000", "/v1/chat/completions"),
        ("http://host:8000/", "/v1/chat/completions"),
        ("http://host:8000/v1", "/chat/completions"),
        ("http://host:8000/v1/", "/chat/completions"),
        ("http://host:8000/api/v1", "/chat/completions"),
        ("", "/v1/chat/completions"),
        (None, "/v1/chat/completions"),
    ],
)
def test_completions_path(base_url, expected):

    assert completions_path(base_url) == expected


def test_payload_and_path():

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == "/v1/chat/completions"

        body = json.loads(request.content)

        assert body["model"] == "demo"

        assert body["messages"] == [
            {"role": "user", "content": "Hi"}
        ]

        assert body["stream"] is True

        assert body["stream_options"] == {"include_usage": True}

        assert body["max_tokens"] == 16

        assert body["temperature"] == 0

        return httpx.Response(
            200,
            text=sse(text_frame("A")) + "\n"
            + sse(finish_frame("stop")) + "\n"
            + "data: [DONE]\n",
        )

    result = run_mock(handler)

    assert result.success

    assert result.provider == "openai"

    assert result.text_chunks == 1


def test_stream_timing(monkeypatch):

    result = run_timed(monkeypatch, [
        (30, sse({"choices": [{"delta": {"role": "assistant"}}]})),
        (80, sse(text_frame("A"))),
        (120, sse(text_frame("B"))),
        (160, sse(text_frame("C"))),
        (175, sse(finish_frame("stop", {
            "prompt_tokens": 42,
            "completion_tokens": 5,
        }))),
        (175, "data: [DONE]"),
    ])

    assert result.success

    assert result.text_chunks == 3

    assert result.timing.ttft_ms == 80

    assert result.last_text_ms == 160

    assert result.timing.tpot_ms == 20

    assert result.timing.client_duration_ms == 175

    assert result.prompt_tokens == 42

    assert result.output_tokens == 5

    assert result.done_reason == "stop"

    # Chunk gaps come from the two 40 ms intervals between text frames
    assert result.itl_p50_ms == 40

    assert result.itl_max_ms == 40


def test_timeline_metadata(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (90, sse(finish_frame("stop"))),
        (90, "data: [DONE]"),
    ])

    assert result.started_at is not None

    assert result.finished_at is not None

    # Offset-aware ISO timestamps
    assert "+" in result.started_at or "Z" in result.started_at

    assert result.request_id is None


def test_usage_missing(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (120, sse(text_frame("B"))),
        (160, sse(finish_frame("stop"))),
        (160, "data: [DONE]"),
    ])

    assert result.success

    # Without a token count the per-token rate stays unknown
    assert result.output_tokens is None

    assert result.timing.tpot_ms is None

    assert result.text_chunks == 2


@pytest.mark.parametrize(
    "usage, expected",
    [
        ({"prompt_tokens": 42, "completion_tokens": 5}, None),
        (
            {
                "prompt_tokens": 42,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            0,
        ),
        (
            {
                "prompt_tokens": 42,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 41},
            },
            41,
        ),
        (
            {"prompt_tokens": 42, "completion_tokens": 5, "cached_tokens": 7},
            7,
        ),
    ],
)
def test_cached_tokens(monkeypatch, usage, expected):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (120, sse(finish_frame("stop"))),
        (120, sse(usage_frame(usage))),
        (120, "data: [DONE]"),
    ])

    assert result.success

    assert result.cached_tokens == expected


def test_done_without_finish_reason(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (100, sse(text_frame("B"))),
        (110, "data: [DONE]"),
    ])

    assert result.success

    assert result.done_reason is None


def test_finish_reason_without_done_marker(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (120, sse(finish_frame("length"))),
    ])

    assert result.success

    assert result.done_reason == "length"


def test_incomplete_stream(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (120, sse(text_frame("B"))),
    ])

    assert not result.success

    assert result.error_type == "incomplete_stream"

    assert result.timing.ttft_ms == 80

    assert result.text_chunks == 2

    assert result.timing.client_duration_ms == 120


def test_empty_response(monkeypatch):

    result = run_timed(monkeypatch, [
        (60, "data: [DONE]"),
    ])

    assert not result.success

    assert result.error_type == "empty_response"

    assert result.text_chunks == 0


@pytest.mark.parametrize(
    "line, expected",
    [
        ('data: {"error": {"message": "oom"}}', "stream_error"),
        ("data: not-json", "invalid_response"),
        ('data: ["unexpected"]', "invalid_response"),
        ('data: {"choices": {"index": 0}}', "invalid_response"),
    ],
)
def test_bad_frames(monkeypatch, line, expected):

    result = run_timed(monkeypatch, [
        (50, line),
    ])

    assert not result.success

    assert result.error_type == expected


def test_comment_lines_are_skipped(monkeypatch):

    result = run_timed(monkeypatch, [
        (20, ": ping"),
        (30, ""),
        (80, sse(text_frame("A"))),
        (100, sse(finish_frame("stop"))),
        (100, "data: [DONE]"),
    ])

    assert result.success

    assert result.timing.ttft_ms == 80


def test_single_body_response(monkeypatch):
    """A server that ignores stream=True still yields one usable record."""

    body = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }

    result = run_timed(monkeypatch, [
        (500, json.dumps(body)),
    ])

    assert result.success

    assert result.text_chunks == 1

    assert result.output_tokens == 2

    assert result.done_reason == "stop"

    # One block cannot give a per-token interval
    assert result.timing.tpot_ms is None


@pytest.mark.parametrize("control", ["event: message", "id: 12", "retry: 2000", "data:   "])
def test_sse_control_and_empty_data_lines_are_skipped(monkeypatch, control):
    result = run_timed(monkeypatch, [(0, control), (10, sse(text_frame("hi"))), (20, "data: [DONE]")])
    assert result.success
    assert result.text_chunks == 1


def test_openai_null_error_is_accepted(monkeypatch):
    frame = text_frame("hi")
    frame["error"] = None
    result = run_timed(monkeypatch, [(10, sse(frame)), (20, "data: [DONE]")])
    assert result.success
    assert result.text_chunks == 1


def test_utf8_split_across_chunks_and_crlf():
    class SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"\xe2'
            yield b'\x82\xac"}}]}\r'
            yield b'\n\r\ndata: [DONE]'

    result = run_mock(lambda request: httpx.Response(200, stream=SplitStream()))
    assert result.success
    assert result.text_chunks == 1


def test_http_error():

    def handler(request):
        return httpx.Response(503, stream=SSEStream([(0, '{"error":"busy"}')]))

    result = run_mock(handler)

    assert not result.success

    assert result.error_type == "http_error"
    assert result.error_detail == 'HTTP 503: {"error":"busy"}'

    assert result.timing.ttft_ms is None


def test_unknown_provider():

    async def run():

        async with httpx.AsyncClient(
            base_url="http://test.invalid",
            transport=httpx.MockTransport(lambda request: httpx.Response(200)),
        ) as client:

            return await inference_client.run_inference(
                client,
                model="demo",
                prompt="Hi",
                provider="transformers",
            )

    with pytest.raises(ValueError, match="provider"):

        asyncio.run(run())

def test_malformed_delta_is_a_failure_not_a_crash(monkeypatch):
    """A wrong field shape must be recorded against the request."""

    result = run_timed(monkeypatch, [
        (50, sse({"choices": [{"delta": "oops"}]})),
    ])

    assert not result.success

    assert result.error_type == "invalid_response"


def test_malformed_message_is_a_failure(monkeypatch):

    result = run_timed(monkeypatch, [
        (50, sse({"choices": [{"message": ["oops"]}]})),
    ])

    assert result.error_type == "invalid_response"


def test_string_token_counts_are_rejected(monkeypatch):

    result = run_timed(monkeypatch, [
        (80, sse(text_frame("A"))),
        (120, sse(text_frame("B"))),
        (160, sse(text_frame("C"))),
        (175, sse(finish_frame("stop", {
            "prompt_tokens": 42,
            "completion_tokens": "5",
        }))),
        (175, "data: [DONE]"),
    ])

    assert result.success

    # A quoted count is missing data, not a number
    assert result.output_tokens is None

    assert result.timing.tpot_ms is None

    assert result.prompt_tokens == 42

    assert result.text_chunks == 3
