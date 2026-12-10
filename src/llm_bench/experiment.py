import asyncio
import math

from dataclasses import dataclass
from datetime import datetime

import httpx

from .client import PROVIDERS
from .monitoring.models import GPUSample
from .monitoring.monitor import monitor_gpu
from .runner import BatchResult, run_batch
from .stats import RequestSummary, summarize_requests

@dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
    """Configuration for one inference benchmark experiment."""

    # Model and input
    model: str
    prompt: str

    # Target service and deployment label
    provider: str = "ollama"
    deployment: str = "local"

    # Workload settings
    num_requests: int = 6
    concurrency: int = 1
    warmup_requests: int = 1

    # Generation settings
    max_tokens: int = 256
    temperature: float = 0.0

    # Timing settings
    timeout_s: float = 180.0
    gpu_interval_s: float = 1.0

    def __post_init__(self):
        """Validate experiment configuration."""

        # Validate model and prompt
        if not self.model.strip() or not self.prompt.strip():

            raise ValueError(
                "model and prompt must not be blank"
            )

        # Validate the target service protocol
        if self.provider not in PROVIDERS:

            raise ValueError(
                f"provider must be one of {PROVIDERS}"
            )

        # Validate the deployment label used in comparisons
        if not self.deployment.strip():

            raise ValueError(
                "deployment must not be blank"
            )

        # Validate integer settings
        for name in (
            "num_requests",
            "concurrency",
            "warmup_requests",
            "max_tokens",
        ):

            value = getattr(self, name)

            minimum = 0 if name == "warmup_requests" else 1

            if type(value) is not int or value < minimum:

                raise ValueError(
                    f"{name} must be an integer >= {minimum}"
                )

        # Validate timing settings
        for name in (
            "timeout_s",
            "gpu_interval_s",
        ):

            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0:

                raise ValueError(
                    f"{name} must be finite and positive"
                )

        # Validate temperature
        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
        ):

            raise ValueError(
                "temperature must be finite and non-negative"
            )

@dataclass(frozen=True, kw_only=True)
class ExperimentResult:
    """Results of one complete inference experiment."""

    # Experiment configuration
    config: ExperimentConfig

    # Formal benchmark results
    formal: BatchResult

    # Formal measurement time range
    formal_started_at: str
    formal_ended_at: str

    # GPU monitoring samples
    gpu_samples: list[GPUSample]

    # Optional warmup results
    warmup: BatchResult | None = None

    @property
    def summary(self) -> RequestSummary:
        """Calculate metrics using formal requests only."""

        return summarize_requests(
            self.formal.results,
            self.formal.elapsed_s,
        )

async def run_experiment(
    client: httpx.AsyncClient,
    config: ExperimentConfig,
) -> ExperimentResult:
    """
    Run a complete inference benchmark experiment.

    Includes optional warmup, concurrent inference,
    GPU monitoring and result collection.
    """

    # Execute a batch using shared experiment settings
    async def batch(
        count: int,
        limit: int,
        warmup: bool = False,
    ) -> BatchResult:

        return await run_batch(
            client,
            model=config.model,
            prompts=[config.prompt] * count,
            concurrency=limit,
            provider=config.provider,
            warmup=warmup,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout_s=config.timeout_s,
        )

    # Create GPU monitoring stop signal
    stop = asyncio.Event()

    # Start background GPU monitoring
    monitor = asyncio.create_task(
        monitor_gpu(
            stop,
            interval_s=config.gpu_interval_s,
        )
    )

    try:

        # Optional warmup stage
        warmup = None

        if config.warmup_requests:

            warmup = await batch(
                config.warmup_requests,
                1,
                warmup=True,
            )

            # Abort if warmup failed
            for request in warmup.results:

                if not request.success:

                    raise RuntimeError(
                        f"Warmup failed: {request.error_type}"
                    )

        # Record formal benchmark start time
        start = datetime.now().astimezone().isoformat()

        # Execute formal benchmark
        formal = await batch(
            config.num_requests,
            config.concurrency,
        )

        # Record formal benchmark end time
        end = datetime.now().astimezone().isoformat()

    finally:

        # Always notify GPU monitoring to stop
        stop.set()

        # Collect GPU monitoring results
        samples = await monitor

    # Build unified experiment result
    return ExperimentResult(
        config=config,
        warmup=warmup,
        formal=formal,
        formal_started_at=start,
        formal_ended_at=end,
        gpu_samples=samples,
    )