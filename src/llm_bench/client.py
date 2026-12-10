import asyncio
import json
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from .metrics import Timing, inter_token_latency, measure_timing

# Inference service protocols supported by this client
PROVIDERS = ("ollama", "openai")

# Default request paths for each protocol
OLLAMA_GENERATE_PATH = "/api/generate"
OPENAI_CHAT_PATH = "/v1/chat/completions"


@dataclass(frozen=True, kw_only=True)
class RequestResult:
    """Metrics and outcome of one inference request."""

    # Basic information
    model: str
    timing: Timing

    # Request status
    error_type: str | None = None
    done_reason: str | None = None

    # Streaming information
    last_text_ms: float | None = None
    text_chunks: int = 0

    # Token metrics
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None

    # Server-side timing metrics
    server_duration_ms: float | None = None
    load_duration_ms: float | None = None
    prefill_duration_ms: float | None = None
    decode_duration_ms: float | None = None

    # Gap between consecutive text chunks
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_max_ms: float | None = None

    # What the transport said, when it said anything
    error_detail: str | None = None

    # Protocol and timeline metadata
    provider: str | None = None
    request_id: int | None = None
    round_index: int | None = None
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def success(self) -> bool:
        return self.error_type is None


def _ms(ns: object) -> float | None:
    if not isinstance(ns, (int, float)) or isinstance(ns, bool):
        return None
    try:
        ms = ns / 1_000_000
    except OverflowError:
        return None
    return ms if math.isfinite(ms) and ms >= 0 else None


def _token_count(value) -> int | None:
    """Accept only a real non-negative integer token count."""

    if type(value) is int and value >= 0:

        return value

    return None


def versioned_path(base_url: str | None, path: str) -> str:
    """
    Apply an ``/v1`` prefix unless the base URL already carries one.

    A service root of ``http://host:8000`` needs ``/v1/models``, while
    ``http://host:8000/v1`` needs only ``/models``. Both shapes are common
    in the wild, and asking the wrong one silently probes a dead route.
    """

    prefix = urlsplit(base_url or "").path.rstrip("/")

    if prefix.endswith("/v1") and path.startswith("/v1/"):

        return path[len("/v1"):]

    return path


def completions_path(base_url: str | None = None) -> str:
    """
    Return the chat completions path for a service base URL.

    A base URL that already ends with ``/v1`` keeps its own prefix, so the
    caller may pass either ``http://host:8000`` or ``http://host:8000/v1``.
    """

    return versioned_path(base_url, OPENAI_CHAT_PATH)


def _status_detail(error: httpx.HTTPStatusError) -> str:
    """
    Status code plus as much of the response body as is readable.

    A bare ``http_error`` sends the reader to the server log. The status and
    Ollama's message ("model not found") usually answer the question on the
    spot.
    """

    response = error.response

    detail = f"HTTP {response.status_code}"

    try:

        body = (response.text or "").strip()

    except Exception:  # a stream that was never read cannot be decoded

        body = ""

    if body:

        detail = f"{detail}: {body[:200]}"

    return detail


def model_matches(model: str, names) -> bool:
    """
    Whether a configured model name is among the names a service reports.

    Names are compared after filling in the implicit ``:latest`` tag, so
    ``qwen2.5`` and ``qwen2.5:latest`` are the same model while ``qwen2.5:7b``
    and ``qwen2.5:72b`` are not. An untagged request is satisfied by any tag
    of that model; a tagged request is not.
    """

    wanted = (model or "").strip()

    if not wanted:

        return False

    wanted_tagged = _tagged(wanted)

    for name in names or ():

        candidate = (name or "").strip()

        if not candidate:

            continue

        if candidate == wanted or _tagged(candidate) == wanted_tagged:

            return True

        if ":" not in wanted and candidate.startswith(f"{wanted}:"):

            return True

    return False


def _tagged(name: str) -> str:
    """Fill in the tag Ollama omits, so comparisons line up."""

    return name if ":" in name else f"{name}:latest"


def _now_iso() -> str:
    """Return the current local time with an explicit UTC offset."""

    return datetime.now().astimezone().isoformat()


async def _utf8_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Decode complete lines strictly, even when split across byte chunks."""
    pending = bytearray()
    async for chunk in response.aiter_bytes():
        # Both parsers ignore blank lines, including the extra one from CRLF.
        *lines, tail = chunk.replace(b"\r", b"\n").split(b"\n")
        for line in lines:
            pending.extend(line)
            if pending:
                yield pending.decode("utf-8")
                pending.clear()
        pending.extend(tail)
    if pending:
        yield pending.decode("utf-8")


@dataclass
class _Recorder:
    """Per-request state shared by the protocol parsers."""

    model: str
    provider: str
    start: float
    started_at: str
    times: list[float] = field(default_factory=list)

    def elapsed_ms(self) -> float:
        """Milliseconds since the request was handed to the transport."""

        return (perf_counter() - self.start) * 1000

    def failed(
        self,
        reason: str,
        detail: str | None = None,
    ) -> RequestResult:
        """Build a failure record that keeps the time already spent."""

        return RequestResult(
            model=self.model,
            provider=self.provider,
            timing=measure_timing(self.times, self.elapsed_ms(), None),
            error_type=reason,
            error_detail=detail,
            text_chunks=len(self.times),
            last_text_ms=self.times[-1] if self.times else None,
            started_at=self.started_at,
            finished_at=_now_iso(),
        )

    def succeeded(
        self,
        *,
        done_reason: str | None = None,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
        output_tokens: int | None = None,
        server_duration_ms: float | None = None,
        load_duration_ms: float | None = None,
        prefill_duration_ms: float | None = None,
        decode_duration_ms: float | None = None,
    ) -> RequestResult:
        """Build a completion record from the observed stream."""

        # Gaps between chunks describe how evenly the stream arrived
        gaps = inter_token_latency(self.times)

        return RequestResult(
            model=self.model,
            provider=self.provider,
            timing=measure_timing(
                self.times,
                self.elapsed_ms(),
                output_tokens,
            ),
            text_chunks=len(self.times),
            last_text_ms=self.times[-1] if self.times else None,
            started_at=self.started_at,
            finished_at=_now_iso(),
            done_reason=done_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            server_duration_ms=server_duration_ms,
            load_duration_ms=load_duration_ms,
            prefill_duration_ms=prefill_duration_ms,
            decode_duration_ms=decode_duration_ms,
            itl_p50_ms=gaps.p50_ms,
            itl_p95_ms=gaps.p95_ms,
            itl_max_ms=gaps.max_ms,
        )


async def run_inference(
    client: httpx.AsyncClient,
    *,
    model: str,
    prompt: str,
    provider: str = "ollama",
    max_tokens: int = 256,
    temperature: float = 0,
    timeout_s: float = 180,
) -> RequestResult:
    """
    Send one streaming inference request and measure its timing.

    Args:
        client: Caller-owned asynchronous HTTP client.
        model: Target model name.
        prompt: Input prompt.
        provider: ``ollama`` for the native generate API,
            ``openai`` for OpenAI-compatible chat completions (vLLM).
        max_tokens: Maximum output tokens.
        temperature: Sampling temperature.
        timeout_s: Timeout for the whole request in seconds.

    Returns:
        A RequestResult describing the outcome, never a raised
        transport error. Failed requests keep the elapsed time and
        any observed first-text latency.

    Raises:
        ValueError: If the provider is unknown.
    """

    if provider not in PROVIDERS:

        raise ValueError(
            f"provider must be one of {PROVIDERS}, got {provider!r}"
        )

    recorder = _Recorder(
        model=model,
        provider=provider,
        start=perf_counter(),
        started_at=_now_iso(),
    )

    try:

        async with asyncio.timeout(timeout_s):

            if provider == "openai":

                return await _openai_stream(
                    client,
                    recorder,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_s=timeout_s,
                )

            return await _ollama_stream(
                client,
                recorder,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )

    except httpx.HTTPStatusError as error:
        return recorder.failed("http_error", _status_detail(error))

    except (TimeoutError, httpx.TimeoutException):
        return recorder.failed("timeout")

    except httpx.RequestError:
        return recorder.failed("network_error")

    except httpx.StreamError as error:
        return recorder.failed("network_error", str(error)[:200] or type(error).__name__)

    except UnicodeDecodeError as error:
        return recorder.failed("invalid_response", str(error)[:200])

    except json.JSONDecodeError:
        return recorder.failed("invalid_response")


async def _ollama_stream(
    client: httpx.AsyncClient,
    recorder: _Recorder,
    *,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
) -> RequestResult:
    """Parse one Ollama native generate stream."""

    # Build request payload
    payload = {
        "model": recorder.model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    async with client.stream(
        "POST",
        OLLAMA_GENERATE_PATH,
        json=payload,
        timeout=timeout_s,
    ) as response:

        if not response.is_success:
            await response.aread()
        response.raise_for_status()

        # Read streaming response
        async for line in _utf8_lines(response):

            if not line.strip():
                continue

            ms = recorder.elapsed_ms()

            chunk = json.loads(line)

            if not isinstance(chunk, dict):
                return recorder.failed("invalid_response")

            if chunk.get("error") is not None:
                return recorder.failed("stream_error")

            # Record non-empty text arrival time
            if chunk.get("response"):
                recorder.times.append(ms)

            # Process final response
            if chunk.get("done") is True:

                if not recorder.times:
                    return recorder.failed("empty_response")

                return recorder.succeeded(
                    done_reason=chunk.get("done_reason"),
                    prompt_tokens=_token_count(chunk.get("prompt_eval_count")),
                    cached_tokens=_token_count(chunk.get("prompt_eval_cached_count")),
                    output_tokens=_token_count(chunk.get("eval_count")),
                    server_duration_ms=_ms(
                        chunk.get("total_duration")
                    ),
                    load_duration_ms=_ms(
                        chunk.get("load_duration")
                    ),
                    prefill_duration_ms=_ms(
                        chunk.get("prompt_eval_duration")
                    ),
                    decode_duration_ms=_ms(
                        chunk.get("eval_duration")
                    ),
                )

        return recorder.failed("incomplete_stream")


async def _openai_stream(
    client: httpx.AsyncClient,
    recorder: _Recorder,
    *,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
) -> RequestResult:
    """Parse one OpenAI-compatible chat completions stream."""

    # Build request payload
    payload = {
        "model": recorder.model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": True,
        "stream_options": {
            "include_usage": True,
        },
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    path = completions_path(str(client.base_url))

    # Usage may arrive in a separate final chunk
    usage: dict = {}

    # Completion markers, either of which ends the measured stream
    done_reason = None
    done_marker = False

    async with client.stream(
        "POST",
        path,
        json=payload,
        timeout=timeout_s,
    ) as response:

        if not response.is_success:
            await response.aread()
        response.raise_for_status()

        async for raw_line in _utf8_lines(response):

            line = raw_line.strip()

            # Skip SSE comments and fields that do not carry the JSON payload.
            if not line or line.startswith((":", "event:", "id:", "retry:")):
                continue

            # Strip the SSE data prefix
            if line.startswith("data:"):
                line = line[len("data:"):].strip()
                if not line:
                    continue

            # Terminal marker of the stream
            if line == "[DONE]":
                done_marker = True
                break

            ms = recorder.elapsed_ms()

            chunk = json.loads(line)

            if not isinstance(chunk, dict):
                return recorder.failed("invalid_response")

            if chunk.get("error") is not None:
                return recorder.failed("stream_error")

            # Accumulate usage reported by the server
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]

            choices = chunk.get("choices")

            # Usage-only chunks carry no choices
            if choices is None:
                continue

            if not isinstance(choices, list):
                return recorder.failed("invalid_response")

            if not choices:
                continue

            choice = choices[0]

            if not isinstance(choice, dict):
                return recorder.failed("invalid_response")

            # Streaming servers use delta, single-body servers use message.
            # Either may be absent, null or malformed; never trust the shape,
            # and report a wrong shape instead of silently reading no text.
            delta = choice.get("delta")
            message = choice.get("message")

            if delta is not None and not isinstance(delta, dict):
                return recorder.failed("invalid_response")

            if message is not None and not isinstance(message, dict):
                return recorder.failed("invalid_response")

            text = None

            if isinstance(delta, dict):
                text = delta.get("content")

            if not text and isinstance(message, dict):
                text = message.get("content")

            if text:
                recorder.times.append(ms)

            if choice.get("finish_reason"):
                done_reason = choice["finish_reason"]

    # A missing completion marker means the stream ended early
    if not done_marker and done_reason is None:
        return recorder.failed("incomplete_stream")

    if not recorder.times:
        return recorder.failed("empty_response")

    # Cached prompt tokens are reported under one of two shapes
    details = usage.get("prompt_tokens_details")

    cached_tokens = None

    if isinstance(details, dict):
        cached_tokens = _token_count(details.get("cached_tokens"))

    if cached_tokens is None:
        cached_tokens = _token_count(usage.get("cached_tokens"))

    return recorder.succeeded(
        done_reason=done_reason,
        prompt_tokens=_token_count(usage.get("prompt_tokens")),
        cached_tokens=cached_tokens,
        output_tokens=_token_count(usage.get("completion_tokens")),
    )
