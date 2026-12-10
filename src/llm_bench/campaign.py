"""Run the same sweep against several deployments in one go.

One sweep talks to one service, so a host-versus-container comparison is three
sweeps, not one. A campaign holds the shared workload and the list of targets,
runs them one after another, and saves each sweep as soon as it finishes so a
long run never has to be repeated because of a later failure.
"""

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .aggregate import SloTargets
from .client import PROVIDERS
from .matrix import (
    MatrixConfig,
    MatrixResult,
    _atomic_write_json,
    run_matrix,
)
from .storage import create_experiment_dir


def _now() -> str:
    return datetime.now().astimezone().isoformat()


@dataclass(frozen=True, kw_only=True)
class Target:
    """One deployment to measure: what it is called and where it listens."""

    deployment: str
    base_url: str

    def __post_init__(self):
        """Both fields identify the target, so neither may be blank."""

        for name in ("deployment", "base_url"):

            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():

                raise ValueError(f"{name} must not be blank")


@dataclass(frozen=True, kw_only=True)
class CampaignConfig:
    """The shared workload plus every deployment it runs against."""

    name: str
    model: str
    prompt: str
    targets: tuple[Target, ...]

    provider: str = "ollama"
    server_parallel: int | None = None

    concurrency: tuple[int, ...] = (1, 2, 4, 8, 16)
    repeats: int = 3
    # Must cover the highest concurrency level, 16 by default
    requests_per_round: int = 16
    warmup_per_round: int = 1

    max_tokens: int = 256
    temperature: float = 0.0
    timeout_s: float = 180.0
    gpu_interval_s: float = 1.0
    rotate: bool = True
    slo: SloTargets | None = None

    def __post_init__(self):
        """Validate once, using the sweep rules, so both layers agree."""

        # Targets arrive as dicts when the request came in over HTTP
        targets = tuple(
            Target(**item) if isinstance(item, dict) else item
            for item in self.targets
        )

        if not targets:

            raise ValueError("targets must not be empty")

        if not all(isinstance(target, Target) for target in targets):

            raise ValueError("targets must be Target instances")

        labels = [target.deployment for target in targets]

        if len(set(labels)) != len(labels):

            raise ValueError(
                "targets must use distinct deployment labels"
            )

        object.__setattr__(self, "targets", targets)

        # Building one representative sweep runs the same checks the runner
        # will apply, and fails here rather than an hour into the campaign.
        self.matrix_config(targets[0])

    def matrix_config(self, target: Target) -> MatrixConfig:
        """The sweep settings for one target."""

        return MatrixConfig(
            name=f"{self.name}-{target.deployment}",
            model=self.model,
            prompt=self.prompt,
            provider=self.provider,
            deployment=target.deployment,
            server_parallel=self.server_parallel,
            concurrency=self.concurrency,
            repeats=self.repeats,
            requests_per_round=self.requests_per_round,
            warmup_per_round=self.warmup_per_round,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            timeout_s=self.timeout_s,
            gpu_interval_s=self.gpu_interval_s,
            rotate=self.rotate,
            slo=self.slo,
        )

    def rounds_per_target(self) -> int:
        """Rounds one target contributes."""

        return len(self.concurrency) * self.repeats

    def total_rounds(self) -> int:
        """Rounds across every target; 45 for five levels, three repeats, three targets."""

        return self.rounds_per_target() * len(self.targets)


@dataclass(frozen=True, kw_only=True)
class CampaignEntry:
    """One finished target of a campaign."""

    target: Target
    folder: Path
    result: MatrixResult


@dataclass(frozen=True, kw_only=True)
class CampaignResult:
    """Everything one campaign produced."""

    config: CampaignConfig
    entries: list[CampaignEntry]
    parent: Path
    started_at: str
    ended_at: str
    cancelled: bool = False


def _entry_data(entry: CampaignEntry) -> dict:
    """JSON view of one finished target."""

    summary = entry.result.summary

    return {
        "deployment": entry.target.deployment,
        "base_url": entry.target.base_url,
        "folder": str(entry.folder),
        "rounds": summary.rounds,
        "total_requests": summary.total_requests,
        "successful_requests": summary.successful_requests,
        "groups": [
            {
                "concurrency": group.concurrency,
                "rounds": group.rounds,
                "successful_requests": group.successful_requests,
                "total_requests": group.total_requests,
                "output_tokens_per_second": asdict(
                    group.output_tokens_per_second
                ),
                "ttft_mean_ms": asdict(group.ttft_mean_ms),
                "tpot_mean_ms": asdict(group.tpot_mean_ms),
                "latency_median_ms": asdict(group.latency_median_ms),
                "goodput": (
                    asdict(group.goodput)
                    if group.goodput is not None
                    else None
                ),
            }
            for group in summary.groups
        ],
    }


def _write_manifest(
    parent: Path,
    config: CampaignConfig,
    entries: list[CampaignEntry],
    *,
    started_at: str,
    finished: bool,
) -> None:
    """Keep the manifest current so a partial campaign is still readable."""

    _atomic_write_json(
        parent / "campaign.json",
        {
            "name": config.name,
            "model": config.model,
            "provider": config.provider,
            "server_parallel": config.server_parallel,
            "concurrency": list(config.concurrency),
            "repeats": config.repeats,
            "requests_per_round": config.requests_per_round,
            "warmup_per_round": config.warmup_per_round,
            "slo": (
                {
                    "ttft_ms": config.slo.ttft_ms,
                    "tpot_ms": config.slo.tpot_ms,
                    "success_rate": config.slo.success_rate,
                }
                if config.slo
                else None
            ),
            "planned_targets": [
                {
                    "deployment": target.deployment,
                    "base_url": target.base_url,
                }
                for target in config.targets
            ],
            "planned_rounds": config.total_rounds(),
            "started_at": started_at,
            "finished": finished,
            "targets": [_entry_data(entry) for entry in entries],
        },
    )


async def run_campaign(
    make_client,
    config: CampaignConfig,
    *,
    root: Path = Path("results"),
    progress=None,
    stop: asyncio.Event | None = None,
    on_start=None,
    on_entry=None,
) -> CampaignResult:
    """
    Run the same sweep against every target, one after another.

    Args:
        make_client: Called with a base URL; returns an ``httpx.AsyncClient``.
        config: The campaign definition.
        root: Directory that receives the campaign folder.
        progress: Called as ``progress(done, total)`` after every round.
        stop: When set, the current round finishes, the sweep is saved and no
            further round or target is started.
        on_start: Optional callback called with the campaign parent directory
            as soon as it is created.
        on_entry: Optional callback called with each ``CampaignEntry`` as soon
            as that target finishes.

    Returns:
        The campaign result, including a folder holding one sweep per target.
    """

    parent = create_experiment_dir(root, prefix="campaign_")

    if on_start is not None:

        on_start(parent)

    started_at = _now()

    total = config.total_rounds()

    done = 0

    entries: list[CampaignEntry] = []

    # An empty manifest exists before the first request, so a crash still
    # leaves the plan on disk next to whatever results were written.
    _write_manifest(
        parent,
        config,
        entries,
        started_at=started_at,
        finished=False,
    )

    for target in config.targets:

        if stop is not None and stop.is_set():

            break

        matrix_config = config.matrix_config(target)

        completed_before = done

        def report(rounds_done: int, rounds_total: int) -> None:

            nonlocal done

            done = completed_before + rounds_done

            if progress is not None:

                progress(done, total)

        target_folder = create_experiment_dir(parent, prefix="sweep_")

        async with make_client(target.base_url) as client:

            result = await run_matrix(
                client,
                matrix_config,
                progress=report,
                stop=stop,
                folder=target_folder,
            )

        entry = CampaignEntry(
            target=target,
            folder=target_folder,
            result=result,
        )

        entries.append(entry)

        if on_entry is not None:

            on_entry(entry)

        _write_manifest(
            parent,
            config,
            entries,
            started_at=started_at,
            finished=False,
        )

    cancelled = bool(stop is not None and stop.is_set())

    _write_manifest(
        parent,
        config,
        entries,
        started_at=started_at,
        finished=not cancelled,
    )

    return CampaignResult(
        config=config,
        entries=entries,
        parent=parent,
        started_at=started_at,
        ended_at=_now(),
        cancelled=cancelled,
    )
