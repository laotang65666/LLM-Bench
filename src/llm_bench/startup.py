import asyncio
import math
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import httpx

from .client import PROVIDERS, RequestResult, versioned_path
from .environment import (
    EnvironmentSnapshot,
    capture_environment,
    probe_service,
)
from .runner import run_batch


# Light endpoints that prove the service answers, never trigger inference
READINESS_PATHS = {
    "ollama": "/api/tags",
    "openai": "/v1/models",
}

# Only the Ollama native API reports which model currently occupies memory
RESIDENT_PATHS = {
    "ollama": "/api/ps",
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


@dataclass(frozen=True, kw_only=True)
class StartupConfig:
    """Configuration for one startup measurement."""

    model: str
    prompt: str

    provider: str = "ollama"
    deployment: str = "local"

    max_tokens: int = 256
    temperature: float = 0.0

    # Probing
    poll_interval_s: float = 0.25
    ready_timeout_s: float = 300.0
    timeout_s: float = 180.0

    # Release the model first so the first request provokes a cold load
    unload_first: bool = False
    unload_timeout_s: float = 120.0

    def __post_init__(self):
        """Validate the measurement settings."""

        for name in ("model", "prompt", "deployment"):

            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():

                raise ValueError(f"{name} must not be blank")

        if self.provider not in PROVIDERS:

            raise ValueError(
                f"provider must be one of {PROVIDERS}"
            )

        for name in (
            "poll_interval_s",
            "ready_timeout_s",
            "timeout_s",
            "unload_timeout_s",
        ):

            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0:

                raise ValueError(
                    f"{name} must be finite and positive"
                )

        if type(self.max_tokens) is not int or self.max_tokens < 1:

            raise ValueError("max_tokens must be an integer >= 1")

        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
        ):

            raise ValueError(
                "temperature must be finite and non-negative"
            )

        if not isinstance(self.unload_first, bool):

            raise ValueError("unload_first must be a boolean")


@dataclass(frozen=True, kw_only=True)
class StartupResult:
    """What one startup measurement observed."""

    config: StartupConfig

    started_at: str
    ended_at: str

    # Whether the weights were already resident when timing began
    cold: bool | None

    # Seconds spent releasing the model, when that was requested
    unload_s: float | None

    # Seconds from the start moment until the service answered
    ready_s: float

    # First request, measured from its own start
    first_token_ms: float | None
    load_ms: float | None
    total_s: float

    request: RequestResult | None
    environment_start: EnvironmentSnapshot | None = None
    environment_end: EnvironmentSnapshot | None = None
    notes: tuple[str, ...] = ()


def _model_matches(names: list[str], model: str) -> bool:
    """Compare a configured model name against reported names."""

    target = model.strip()

    for name in names:

        candidate = name.strip()

        if candidate == target:
            return True

        # Ollama omits the implicit ":latest" tag
        if candidate.split(":")[0] == target.split(":")[0]:
            return True

    return False


async def service_ready(
    client: httpx.AsyncClient,
    provider: str,
    timeout_s: float = 5.0,
) -> bool:
    """True when the service answers a light query."""

    path = versioned_path(
        str(client.base_url),
        READINESS_PATHS[provider],
    )

    try:

        response = await client.get(path, timeout=timeout_s)

    except httpx.HTTPError:

        return False

    return response.status_code == 200


async def resident_models(
    client: httpx.AsyncClient,
    provider: str,
    timeout_s: float = 5.0,
) -> list[str] | None:
    """
    Names of the models currently occupying memory.

    Returns None when the protocol cannot report residency, which is
    different from an empty list.
    """

    path = RESIDENT_PATHS.get(provider)

    if path is None:

        return None

    try:

        response = await client.get(path, timeout=timeout_s)

        response.raise_for_status()

        payload = response.json()

    except (httpx.HTTPError, ValueError):

        return None

    entries = payload.get("models") if isinstance(payload, dict) else None

    if not isinstance(entries, list):

        return None

    names = []

    for entry in entries:

        if not isinstance(entry, dict):
            continue

        name = entry.get("name") or entry.get("model")

        if isinstance(name, str):
            names.append(name)

    return names


async def release_model(
    client: httpx.AsyncClient,
    model: str,
    poll_interval_s: float,
    timeout_s: float,
    unload_timeout_s: float,
) -> tuple[bool, float]:
    """
    Ask Ollama to unload the model and wait until it is gone.

    Returns whether it was released and how long that took.
    """

    started = perf_counter()

    try:

        await client.post(
            "/api/generate",
            json={
                "model": model,
                "keep_alive": 0,
            },
            timeout=timeout_s,
        )

    except httpx.HTTPError:

        return False, perf_counter() - started

    while perf_counter() - started < unload_timeout_s:

        names = await resident_models(client, "ollama")

        if names is not None and not _model_matches(names, model):

            return True, perf_counter() - started

        await asyncio.sleep(poll_interval_s)

    return False, perf_counter() - started


async def measure_startup(
    client: httpx.AsyncClient,
    config: StartupConfig,
) -> StartupResult:
    """
    Measure how long the service needs to become usable and how long the
    first request waits for the weights.

    Call this the moment a container or process is started: ``ready_s`` then
    counts from that moment. With ``unload_first`` the model is released
    first, so the first request pays a cold load that the server reports
    separately from prefill and decode.
    """

    notes: list[str] = []

    unload_s: float | None = None

    if config.unload_first:

        if config.provider != "ollama":

            notes.append(
                "unload_first ignored: only the ollama native API can "
                "release a model"
            )

        else:

            released, unload_s = await release_model(
                client,
                config.model,
                poll_interval_s=config.poll_interval_s,
                timeout_s=config.timeout_s,
                unload_timeout_s=config.unload_timeout_s,
            )

            if not released:

                notes.append(
                    "model was not released within the unload timeout"
                )

    # State right before timing begins
    environment_start = capture_environment(
        await probe_service(client, config.provider)
    )

    names = await resident_models(client, config.provider)

    if names is None:

        cold = None

        notes.append(
            "service does not report resident models; cold start unknown"
        )

    else:

        cold = not _model_matches(names, config.model)

    started_at = _now_iso()

    # Everything below is measured from this instant
    t0 = perf_counter()

    ready_s = await wait_until_ready(
        client,
        config.provider,
        poll_interval_s=config.poll_interval_s,
        ready_timeout_s=config.ready_timeout_s,
    )

    if ready_s is None:

        raise RuntimeError(
            f"service did not answer within {config.ready_timeout_s:g} s"
        )

    batch = await run_batch(
        client,
        model=config.model,
        prompts=[config.prompt],
        concurrency=1,
        provider=config.provider,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        timeout_s=config.timeout_s,
    )

    request = batch.results[0]

    total_s = perf_counter() - t0

    if not request.success:

        notes.append(
            f"first request failed: {request.error_type}"
        )

    if request.load_duration_ms is None:

        notes.append(
            "server did not report a load duration"
        )

    elif request.load_duration_ms <= 0:

        notes.append(
            "server reported no load: the weights were already resident"
        )

    return StartupResult(
        config=config,
        started_at=started_at,
        ended_at=_now_iso(),
        cold=cold,
        unload_s=unload_s,
        ready_s=ready_s,
        first_token_ms=request.timing.ttft_ms,
        load_ms=request.load_duration_ms,
        total_s=total_s,
        request=request,
        environment_start=environment_start,
        environment_end=capture_environment(
            await probe_service(client, config.provider)
        ),
        notes=tuple(notes),
    )


async def wait_until_ready(
    client: httpx.AsyncClient,
    provider: str,
    *,
    poll_interval_s: float,
    ready_timeout_s: float,
) -> float | None:
    """Poll until the service answers; return the wait, or None on timeout."""

    started = perf_counter()

    while perf_counter() - started < ready_timeout_s:

        if await service_ready(client, provider):

            return perf_counter() - started

        await asyncio.sleep(poll_interval_s)

    return None
