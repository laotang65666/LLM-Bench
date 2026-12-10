import asyncio
import csv
import io
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import httpx

from .aggregate import MatrixSummary, SloTargets, summarize_matrix
from .client import PROVIDERS
from .environment import (
    EnvironmentSnapshot,
    capture_environment,
    probe_service,
)
from .monitoring.models import GPUSample
from .monitoring.monitor import monitor_gpu
from .runner import BatchResult, run_batch


@dataclass(frozen=True, kw_only=True)
class MatrixConfig:
    """Configuration for one parameter sweep."""

    # Identification
    name: str
    model: str
    prompt: str

    # Target service and deployment label
    provider: str = "ollama"
    deployment: str = "local"

    # Server side parallelism, declared by the operator rather than measured.
    # Without it a concurrency number cannot be interpreted: the same client
    # concurrency is pure queueing at 1 and real batching above 1.
    server_parallel: int | None = None

    # Sweep definition
    concurrency: tuple[int, ...] = (1,)
    repeats: int = 1
    requests_per_round: int = 6
    warmup_per_round: int = 1

    # Generation settings
    max_tokens: int = 256
    temperature: float = 0.0

    # Timing settings
    timeout_s: float = 180.0
    gpu_interval_s: float = 1.0

    # Rotate the order of concurrency levels between repeats
    rotate: bool = True

    # Optional service objectives, used to compute goodput
    slo: SloTargets | None = None

    def __post_init__(self):
        """Validate the sweep and normalize the concurrency levels."""

        # A dict arrives when a saved config is read back
        if isinstance(self.slo, dict):

            object.__setattr__(
                self,
                "slo",
                SloTargets(**self.slo),
            )

        if self.slo is not None and not isinstance(
            self.slo,
            SloTargets,
        ):

            raise ValueError(
                "slo must be SloTargets or a mapping of its fields"
            )

        for name in ("name", "model", "prompt", "deployment"):

            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():

                raise ValueError(f"{name} must not be blank")

        if self.provider not in PROVIDERS:

            raise ValueError(
                f"provider must be one of {PROVIDERS}"
            )

        if self.server_parallel is not None and (
            type(self.server_parallel) is not int
            or self.server_parallel < 1
        ):

            raise ValueError(
                "server_parallel must be an integer >= 1 or None"
            )

        # A sweep needs at least one concurrency level
        levels = tuple(self.concurrency)

        if not levels:

            raise ValueError("concurrency must not be empty")

        for level in levels:

            if type(level) is not int or level < 1:

                raise ValueError(
                    "concurrency levels must be integers >= 1"
                )

        if len(set(levels)) != len(levels):

            raise ValueError("concurrency levels must be unique")

        # Store as an immutable tuple so the config can be hashed and compared
        object.__setattr__(self, "concurrency", levels)

        for name, minimum in (
            ("repeats", 1),
            ("warmup_per_round", 0),
            ("max_tokens", 1),
        ):

            value = getattr(self, name)

            if type(value) is not int or value < minimum:

                raise ValueError(
                    f"{name} must be an integer >= {minimum}"
                )

        if type(self.requests_per_round) is not int:

            raise ValueError("requests_per_round must be an integer")

        # Every concurrency level must fit inside one round
        if self.requests_per_round < max(levels):

            raise ValueError(
                "requests_per_round must be at least the highest "
                "concurrency level"
            )

        for name in ("timeout_s", "gpu_interval_s"):

            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0:

                raise ValueError(
                    f"{name} must be finite and positive"
                )

        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
        ):

            raise ValueError(
                "temperature must be finite and non-negative"
            )

        if not isinstance(self.rotate, bool):

            raise ValueError("rotate must be a boolean")


@dataclass(frozen=True, kw_only=True)
class Round:
    """One planned round of the sweep."""

    index: int
    repeat: int
    concurrency: int


@dataclass(frozen=True, kw_only=True)
class RoundResult:
    """Outcome of one executed round."""

    round: Round
    started_at: str
    ended_at: str
    formal: BatchResult
    gpu_samples: list[GPUSample]
    warmup: BatchResult | None = None


@dataclass(frozen=True, kw_only=True)
class MatrixResult:
    """All rounds of one sweep plus its aggregate view."""

    config: MatrixConfig
    rounds: list[RoundResult]
    started_at: str
    ended_at: str

    # Machine and service state before and after the sweep
    environment_start: EnvironmentSnapshot | None = None
    environment_end: EnvironmentSnapshot | None = None

    @property
    def summary(self) -> MatrixSummary:
        """Aggregate rounds by concurrency level."""

        return summarize_matrix(self)


def plan_rounds(config: MatrixConfig) -> list[Round]:
    """
    Expand the sweep into an ordered list of rounds.

    Rounds run repeat by repeat, and each repeat walks the concurrency
    levels in the configured order. With rotation enabled the starting
    level shifts by one per repeat, so slow drift in the machine does not
    always land on the same concurrency level.
    """

    rounds: list[Round] = []

    for repeat in range(config.repeats):

        levels = list(config.concurrency)

        if config.rotate:

            shift = repeat % len(levels)

            levels = levels[shift:] + levels[:shift]

        for level in levels:

            rounds.append(
                Round(
                    index=len(rounds),
                    repeat=repeat,
                    concurrency=level,
                )
            )

    return rounds


def total_requests(config: MatrixConfig) -> int:
    """Formal plus warmup requests the sweep will send."""

    per_round = (
        config.requests_per_round
        + config.warmup_per_round
    )

    return len(plan_rounds(config)) * per_round


def plan_text(config: MatrixConfig) -> str:
    """Human-readable preview of the sweep before it runs."""

    rounds = plan_rounds(config)

    lines = [
        f"name: {config.name}",
        f"provider: {config.provider}",
        f"deployment: {config.deployment}",
        f"model: {config.model}",
        f"concurrency: {list(config.concurrency)}",
        f"repeats: {config.repeats}",
        f"rounds: {len(rounds)}",
        f"requests per round: {config.requests_per_round}",
        f"warmup per round: {config.warmup_per_round}",
        f"total requests: {total_requests(config)}",
        "order:",
    ]

    for round_ in rounds:

        lines.append(
            f"  #{round_.index} repeat {round_.repeat} "
            f"concurrency {round_.concurrency}"
        )

    return "\n".join(lines)


async def run_matrix(
    client: httpx.AsyncClient,
    config: MatrixConfig,
    *,
    progress=None,
    stop: asyncio.Event | None = None,
    folder: Path | None = None,
) -> MatrixResult:
    """
    Execute every planned round in order.

    Each round samples the GPU separately, so the resulting samples can be
    attributed to the round that produced them. A warmup failure aborts the
    sweep; a formal failure is recorded and the sweep continues.

    Args:
        progress: Called as ``progress(done, total)`` after every round, so a
            caller can report how far the sweep has got.
        stop: When set, no further round is started. Rounds already finished
            are kept, which is what a cancelled run should return.
        folder: Optional directory to persist completed rounds incrementally
            as each round finishes.
    """

    started_at = datetime.now().astimezone().isoformat()

    sweep_dir = Path(folder) if folder is not None else None

    if sweep_dir is not None:

        sweep_dir.mkdir(parents=True, exist_ok=True)

        _atomic_write_json(sweep_dir / "config.json", asdict(config))

        _atomic_write_json(
            sweep_dir / "rounds.json",
            {
                "name": config.name,
                "started_at": started_at,
                "ended_at": None,
                "rounds": [],
            },
        )

    # Record what is deployed and on which machine before any request
    service_start = await probe_service(client, config.provider)

    environment_start = await asyncio.to_thread(
        capture_environment,
        service_start,
    )

    if sweep_dir is not None:

        _write_environment_file(sweep_dir, environment_start, None)

    planned = plan_rounds(config)

    results: list[RoundResult] = []

    completed_normally = False

    try:

        for round_ in planned:

            if stop is not None and stop.is_set():

                break

            results.append(
                await _run_round(client, config, round_)
            )

            if sweep_dir is not None:

                _write_matrix_snapshot(
                    sweep_dir,
                    config=config,
                    rounds=results,
                    started_at=started_at,
                    ended_at=None,
                    environment_start=environment_start,
                    environment_end=None,
                    include_summary=True,
                )

            if progress is not None:

                progress(len(results), len(planned))

        # Capture again so a mid-sweep change becomes visible
        service_end = await probe_service(client, config.provider)

        environment_end = await asyncio.to_thread(
            capture_environment,
            service_end,
        )

        ended_at = datetime.now().astimezone().isoformat()

        if sweep_dir is not None:

            _write_matrix_snapshot(
                sweep_dir,
                config=config,
                rounds=results,
                started_at=started_at,
                ended_at=ended_at,
                environment_start=environment_start,
                environment_end=environment_end,
                include_summary=True,
            )

            _write_environment_file(
                sweep_dir,
                environment_start,
                environment_end,
            )

        completed_normally = True

        return MatrixResult(
            config=config,
            rounds=results,
            started_at=started_at,
            ended_at=ended_at,
            environment_start=environment_start,
            environment_end=environment_end,
        )

    finally:

        if not completed_normally and sweep_dir is not None:

            _write_matrix_snapshot(
                sweep_dir,
                config=config,
                rounds=results,
                started_at=started_at,
                ended_at=datetime.now().astimezone().isoformat(),
                environment_start=environment_start,
                environment_end=None,
                include_summary=bool(results),
            )


async def _run_round(
    client: httpx.AsyncClient,
    config: MatrixConfig,
    round_: Round,
) -> RoundResult:
    """Run the warmup and formal stage of one round."""

    # Create GPU monitoring stop signal
    stop = asyncio.Event()

    # Start background GPU monitoring
    monitor = asyncio.create_task(
        monitor_gpu(
            stop,
            interval_s=config.gpu_interval_s,
        )
    )

    started_at = datetime.now().astimezone().isoformat()

    try:

        # Optional serial warmup
        warmup = None

        if config.warmup_per_round:

            warmup = await run_batch(
                client,
                model=config.model,
                prompts=[config.prompt] * config.warmup_per_round,
                concurrency=1,
                provider=config.provider,
                warmup=True,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                timeout_s=config.timeout_s,
            )

            for request in warmup.results:

                if not request.success:

                    raise RuntimeError(
                        f"Warmup failed: {request.error_type}"
                        + (
                            f" ({request.error_detail})"
                            if request.error_detail
                            else ""
                        )
                    )

        # Formal stage at the planned concurrency
        formal = await run_batch(
            client,
            model=config.model,
            prompts=[config.prompt] * config.requests_per_round,
            concurrency=round_.concurrency,
            provider=config.provider,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout_s=config.timeout_s,
        )

        ended_at = datetime.now().astimezone().isoformat()

    finally:

        # Always notify GPU monitoring to stop
        stop.set()

        samples = await monitor

    # Tag every sample with the round that produced it
    tagged = [
        replace(sample, round_index=round_.index)
        for sample in samples
    ]

    # Tag every request with its round
    formal = _tag_round(formal, round_.index)

    if warmup is not None:
        warmup = _tag_round(warmup, round_.index)

    return RoundResult(
        round=round_,
        started_at=started_at,
        ended_at=ended_at,
        formal=formal,
        warmup=warmup,
        gpu_samples=tagged,
    )


def _tag_round(batch: BatchResult, round_index: int) -> BatchResult:
    """Attach the round index to every request in a batch."""

    return replace(
        batch,
        results=[
            replace(result, round_index=round_index)
            for result in batch.results
        ],
    )


def _atomic_write_text(path: Path, text: str, *, newline: str | None = None) -> None:
    """Write text to a sibling temporary file and atomically replace target."""

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    tmp_path = Path(tmp_name)

    try:

        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as handle:

            handle.write(text)

            handle.flush()

            os.fsync(handle.fileno())

        os.replace(tmp_path, path)

    except BaseException:

        try:

            tmp_path.unlink(missing_ok=True)

        except OSError:

            pass

        raise


def _atomic_write_json(path: Path, data: dict | list) -> None:
    """Serialize JSON and replace target atomically."""

    text = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    _atomic_write_text(path, text + "\n")


def _batch_data(batch: BatchResult) -> dict:
    """Convert a batch result into JSON-compatible data."""

    return {
        "elapsed_s": batch.elapsed_s,
        "concurrency": batch.concurrency,
        "warmup": batch.warmup,
        "started_at": batch.started_at,
        "results": [
            {
                **asdict(r),
                "success": r.success,
            }
            for r in batch.results
        ],
    }


def _round_data(round_: RoundResult) -> dict:
    """Convert one executed round into JSON-compatible data."""

    return {
        "index": round_.round.index,
        "repeat": round_.round.repeat,
        "concurrency": round_.round.concurrency,
        "started_at": round_.started_at,
        "ended_at": round_.ended_at,
        "warmup": (
            _batch_data(round_.warmup)
            if round_.warmup
            else None
        ),
        "formal": _batch_data(round_.formal),
    }


def _write_gpu_csv(path: Path, samples: list[GPUSample]) -> None:
    """Write GPU samples to a sibling temp file and atomically replace."""

    columns = [field.name for field in fields(GPUSample)] + [
        "memory_usage_pct"
    ]

    buffer = io.StringIO(newline="")

    writer = csv.DictWriter(buffer, fieldnames=columns)

    writer.writeheader()

    for sample in samples:

        row = asdict(sample)

        row["memory_usage_pct"] = sample.memory_usage_pct

        writer.writerow(row)

    _atomic_write_text(path, buffer.getvalue(), newline="")


def _write_environment_file(
    folder: Path,
    environment_start: EnvironmentSnapshot | None,
    environment_end: EnvironmentSnapshot | None,
) -> None:
    """Write environment.json atomically."""

    _atomic_write_json(
        folder / "environment.json",
        {
            "started": (
                asdict(environment_start)
                if environment_start
                else None
            ),
            "ended": (
                asdict(environment_end)
                if environment_end
                else None
            ),
        },
    )


def _write_matrix_snapshot(
    folder: Path,
    *,
    config: MatrixConfig,
    rounds: list[RoundResult],
    started_at: str,
    ended_at: str | None,
    environment_start: EnvironmentSnapshot | None,
    environment_end: EnvironmentSnapshot | None,
    include_summary: bool,
) -> None:
    """Flush rounds, GPU samples, and optional summary into a sweep folder."""

    _atomic_write_json(
        folder / "rounds.json",
        {
            "name": config.name,
            "started_at": started_at,
            "ended_at": ended_at,
            "rounds": [_round_data(round_) for round_ in rounds],
        },
    )

    _write_gpu_csv(
        folder / "gpu.csv",
        [
            sample
            for round_ in rounds
            for sample in round_.gpu_samples
        ],
    )

    if include_summary:

        partial = MatrixResult(
            config=config,
            rounds=list(rounds),
            started_at=started_at,
            ended_at=ended_at or "",
            environment_start=environment_start,
            environment_end=environment_end,
        )

        _atomic_write_json(
            folder / "summary.json",
            {
                "started_at": started_at,
                "ended_at": ended_at,
                **asdict(partial.summary),
            },
        )
