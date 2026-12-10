import csv
import json
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from .experiment import ExperimentResult
from .runner import BatchResult

from llm_bench.monitoring.models import GPUSample
from llm_bench.matrix import MatrixResult
from llm_bench.startup import StartupResult


def create_experiment_dir(
    root: Path = Path("results"),
    prefix: str = "experiment_",
) -> Path:
    """Create a unique experiment directory."""

    # Accept a plain string from command line callers
    root = Path(root)

    # Create the root directory if necessary
    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate a timestamp-based prefix
    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_"
    )

    # Create a unique experiment directory
    return Path(
        mkdtemp(
            prefix=prefix + stamp,
            dir=root,
        )
    )


def save_json(
    path: Path,
    data: dict | list,
    overwrite: bool = False,
) -> None:
    """Save JSON data, refusing to overwrite unless asked to."""

    # Serialize before creating the file
    text = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    # Create a new file exclusively unless a caller maintains the file
    mode = "w" if overwrite else "x"

    with path.open(mode, encoding="utf-8") as f:
        f.write(text + "\n")


def save_gpu_csv(
    path: Path,
    samples: list[GPUSample],
) -> None:
    """Save GPU samples without overwriting existing files."""

    # Extract dataclass field names
    columns = [
        field.name for field in fields(GPUSample)
    ]

    # Add calculated metrics
    columns.append("memory_usage_pct")

    # Create a new CSV file
    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        # Write CSV header
        writer.writeheader()

        # Write GPU samples
        for sample in samples:

            row = asdict(sample)

            row["memory_usage_pct"] = (
                sample.memory_usage_pct
            )

            writer.writerow(row)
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

def save_experiment(
    result: ExperimentResult,
    root: Path = Path("results"),
) -> Path:
    """Save a complete experiment and return its directory."""

    # Build request records
    requests = {

        "warmup": (
            _batch_data(result.warmup)
            if result.warmup
            else None
        ),

        "formal": _batch_data(result.formal),
    }

    # Build performance summary
    summary = {
        "formal_started_at": result.formal_started_at,

        "formal_ended_at": result.formal_ended_at,

        # Comparison context, disclosed when results are diffed
        "model": result.config.model,
        "provider": result.config.provider,
        "deployment": result.config.deployment,
        "server_parallel": getattr(
            result.config,
            "server_parallel",
            None,
        ),

        **asdict(result.summary),
    }

    # Create experiment directory
    folder = create_experiment_dir(root)

    # Save experiment configuration
    save_json(
        folder / "config.json",
        asdict(result.config),
    )

    # Save individual request records
    save_json(
        folder / "requests.json",
        requests,
    )

    # Save GPU monitoring samples
    save_gpu_csv(
        folder / "gpu.csv",
        result.gpu_samples,
    )

    # Save performance summary
    save_json(
        folder / "summary.json",
        summary,
    )

    return folder


def _round_data(round_) -> dict:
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


def save_matrix(
    result: MatrixResult,
    root: Path = Path("results"),
) -> Path:
    """Save a complete sweep and return its directory."""

    # Aggregate rounds before writing, so the files agree
    summary = result.summary

    # Create a sweep directory
    folder = create_experiment_dir(
        root,
        prefix="sweep_",
    )

    # Save sweep configuration
    save_json(
        folder / "config.json",
        asdict(result.config),
    )

    # Save per-round records in execution order
    save_json(
        folder / "rounds.json",
        {
            "name": result.config.name,
            "started_at": result.started_at,
            "ended_at": result.ended_at,
            "rounds": [
                _round_data(round_) for round_ in result.rounds
            ],
        },
    )

    # Save every GPU sample, tagged with its round
    save_gpu_csv(
        folder / "gpu.csv",
        [
            sample
            for round_ in result.rounds
            for sample in round_.gpu_samples
        ],
    )

    # Save the aggregate view
    save_json(
        folder / "summary.json",
        {
            "started_at": result.started_at,
            "ended_at": result.ended_at,
            **asdict(summary),
        },
    )

    # Save the machine and service state seen before and after the sweep
    save_json(
        folder / "environment.json",
        {
            "started": (
                asdict(result.environment_start)
                if result.environment_start
                else None
            ),
            "ended": (
                asdict(result.environment_end)
                if result.environment_end
                else None
            ),
        },
    )

    return folder


def save_startup(
    result: StartupResult,
    root: Path = Path("results"),
) -> Path:
    """Save one startup measurement and return its directory."""

    folder = create_experiment_dir(
        root,
        prefix="startup_",
    )

    # Save the measurement settings
    save_json(
        folder / "config.json",
        asdict(result.config),
    )

    # Save the measurement itself, with the first request kept verbatim
    save_json(
        folder / "startup.json",
        {
            "model": result.config.model,
            "provider": result.config.provider,
            "deployment": result.config.deployment,
            "started_at": result.started_at,
            "ended_at": result.ended_at,
            "cold": result.cold,
            "unload_s": result.unload_s,
            "ready_s": result.ready_s,
            "first_token_ms": result.first_token_ms,
            "load_ms": result.load_ms,
            "total_s": result.total_s,
            "notes": list(result.notes),
            "request": (
                {
                    **asdict(result.request),
                    "success": result.request.success,
                }
                if result.request
                else None
            ),
        },
    )

    # Save the machine state around the measurement
    save_json(
        folder / "environment.json",
        {
            "started": (
                asdict(result.environment_start)
                if result.environment_start
                else None
            ),
            "ended": (
                asdict(result.environment_end)
                if result.environment_end
                else None
            ),
        },
    )

    return folder