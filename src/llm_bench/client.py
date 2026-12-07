import asyncio
import json
from dataclasses import dataclass
from time import perf_counter

import httpx

from .metrics import Timing, measure_timing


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

    @property
    def success(self) -> bool:
        return self.error_type is None

def _ms(ns: int | None) -> float | None:
    return None if ns is None else ns / 1_000_000 

async def run_inference(
    client: httpx.AsyncClient,
    *,
    model: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0,
    timeout_s: float = 180,
) -> RequestResult:

    # Build request payload
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    # Initialize timing
    times = []
    start = perf_counter()

    # Build a failed request result
    def failed(reason):
        elapsed = (perf_counter() - start) * 1000

        return RequestResult(
            model=model,
            timing=measure_timing(times, elapsed, None),
            error_type=reason,
            text_chunks=len(times),
            last_text_ms=times[-1] if times else None,
        )

    try:
        async with asyncio.timeout(timeout_s):

            async with client.stream(
                "POST",
                "/api/generate",
                json=payload,
                timeout=timeout_s,
            ) as response:

                response.raise_for_status()

                # Read streaming response
                async for line in response.aiter_lines():

                    if not line.strip():
                        continue

                    ms = (perf_counter() - start) * 1000

                    chunk = json.loads(line)

                    if not isinstance(chunk, dict):
                        return failed("invalid_response")

                    if "error" in chunk:
                        return failed("stream_error")

                    # Record non-empty text arrival time
                    if chunk.get("response"):
                        times.append(ms)

                    # Process final response
                    if chunk.get("done") is True:

                        if not times:
                            return failed("empty_response")

                        tokens = chunk.get("eval_count")

                        return RequestResult(
                            model=model,
                            timing=measure_timing(times, ms, tokens),
                            text_chunks=len(times),
                            last_text_ms=times[-1],
                            done_reason=chunk.get("done_reason"),
                            prompt_tokens=chunk.get("prompt_eval_count"),
                            cached_tokens=chunk.get(
                                "prompt_eval_cached_count"
                            ),
                            output_tokens=tokens,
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

                return failed("incomplete_stream")

    except httpx.HTTPStatusError:
        return failed("http_error")

    except (TimeoutError, httpx.TimeoutException):
        return failed("timeout")

    except httpx.RequestError:
        return failed("network_error")

    except json.JSONDecodeError:
        return failed("invalid_response")   