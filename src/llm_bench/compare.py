import json
from dataclasses import dataclass
from pathlib import Path


# Fields that must match before two sweeps can be compared directly
COMPARABLE_FIELDS = (
    ("server_parallel", "server parallelism"),
    ("model", "model"),
    ("provider", "protocol"),
    ("max_tokens", "output limit"),
    ("temperature", "temperature"),
    ("requests_per_round", "requests per round"),
    ("warmup_per_round", "warmup per round"),
    ("prompt", "prompt"),
    ("gpu", "GPU"),
    ("driver", "driver"),
)


@dataclass(frozen=True, kw_only=True)
class SweepRecord:
    """One saved sweep, reduced to what a comparison needs."""

    folder: Path
    name: str
    provider: str
    deployment: str
    server_parallel: int | None
    model: str
    prompt: str
    max_tokens: int | None
    temperature: float | None
    requests_per_round: int | None
    warmup_per_round: int | None
    gpu: str | None
    driver: str | None
    groups: list[dict]

    def group(self, concurrency: int) -> dict | None:
        """Return the aggregate of one concurrency level."""

        for group in self.groups:

            if group.get("concurrency") == concurrency:
                return group

        return None


def _read_json(path: Path) -> dict:
    """Read one JSON document or fail with a message naming the file."""

    try:

        return json.loads(path.read_text(encoding="utf-8-sig"))

    except OSError as error:

        raise ValueError(f"cannot read {path.name}: {error}") from None

    except ValueError as error:

        raise ValueError(f"{path.name} is not valid JSON") from None


def load_sweep(folder: Path) -> SweepRecord:
    """
    Load one sweep directory.

    Raises:
        ValueError: If a required file is missing or unreadable.
    """

    folder = Path(folder)

    config = _read_json(folder / "config.json")

    summary = _read_json(folder / "summary.json")

    # The environment snapshot is optional for sweeps saved by older versions
    environment = {}

    try:

        environment = _read_json(folder / "environment.json")

    except ValueError:

        environment = {}

    started = environment.get("started") or {}

    gpus = started.get("gpus") or []

    first_gpu = gpus[0] if gpus and isinstance(gpus[0], dict) else {}

    # A single-round experiment directory also has config and summary files,
    # but its summary groups by nothing. Loading it as an empty sweep would
    # produce a silent, meaningless table.
    raw_groups = summary.get("groups")

    if not isinstance(raw_groups, list) or not raw_groups:

        raise ValueError(
            f"{folder.name} has no per-concurrency groups; "
            "pass a sweep_* directory produced by the matrix runner"
        )

    return SweepRecord(
        folder=folder,
        name=str(config.get("name") or folder.name),
        provider=str(config.get("provider") or summary.get("provider") or "unknown"),
        deployment=str(
            config.get("deployment")
            or summary.get("deployment")
            or "unknown"
        ),
        model=str(config.get("model") or summary.get("model") or "unknown"),
        server_parallel=(
            config.get("server_parallel")
            if config.get("server_parallel") is not None
            else summary.get("server_parallel")
        ),
        prompt=str(config.get("prompt") or ""),
        max_tokens=config.get("max_tokens"),
        temperature=config.get("temperature"),
        requests_per_round=config.get("requests_per_round"),
        warmup_per_round=config.get("warmup_per_round"),
        gpu=first_gpu.get("name"),
        driver=first_gpu.get("driver_version"),
        groups=[
            group for group in raw_groups
            if isinstance(group, dict)
        ],
    )


def _field_value(record: SweepRecord, name: str):
    """Read one comparability field from a record."""

    if name == "gpu":

        return record.gpu

    if name == "driver":

        return record.driver

    return getattr(record, name)


def describe_differences(records: list[SweepRecord]) -> list[dict]:
    """
    What makes these sweeps not directly comparable, as data.

    Each item says which field, whether it differs or is simply unrecorded,
    and the values seen. Callers render it in their own language; the English
    sentences below are one rendering, not the only one.
    """

    notes = []

    for field, label in COMPARABLE_FIELDS:

        values = {
            _field_value(record, field)
            for record in records
        }

        reported = {
            value for value in values
            if value is not None
        }

        if len(reported) > 1:

            notes.append({
                "field": field,
                "label": label,
                "kind": "differs",
                "values": sorted(str(value) for value in reported),
            })

        elif None in values:

            missing = sum(
                1 for record in records
                if _field_value(record, field) is None
            )

            notes.append({
                "field": field,
                "label": label,
                "kind": "missing",
                "missing": missing,
                "total": len(records),
            })

    if len({record.deployment for record in records}) == 1:

        notes.append({
            "field": "deployment",
            "label": "deployment",
            "kind": "single-deployment",
        })

    return notes


def disclosable_differences(records: list[SweepRecord]) -> list[str]:
    """
    Describe what makes these sweeps not directly comparable.

    An empty list means every controlled field matched. Differences are
    reported instead of hidden, because a comparison between unlike setups
    says nothing about the deployment itself.
    """

    notes = []

    for item in describe_differences(records):

        if item["kind"] == "differs":

            notes.append(
                f"{item['label']} differs: "
                + ", ".join(item["values"])
            )

        elif item["kind"] == "missing":

            notes.append(
                f"{item['label']} not recorded in "
                f"{item['missing']} of {item['total']} sweeps"
            )

        else:

            notes.append(
                "all results share one deployment label, so this "
                "comparison measures repeatability rather than a "
                "deployment difference"
            )

    return notes


def concurrency_levels(records: list[SweepRecord]) -> list[int]:
    """Union of the concurrency levels present in any sweep."""

    levels = {
        group.get("concurrency")
        for record in records
        for group in record.groups
    }

    return sorted(
        level for level in levels
        if isinstance(level, int)
    )


def _number(group: dict | None, key: str, digits: int = 2) -> str:
    """Format the median of one metric, or N/A when unavailable."""

    if not group:

        return "N/A"

    metric = group.get(key)

    if not isinstance(metric, dict):

        return "N/A"

    value = metric.get("median")

    if not isinstance(value, (int, float)):

        return "N/A"

    return f"{value:.{digits}f}"


def format_comparison(records: list[SweepRecord]) -> str:
    """Render the per-concurrency table plus the disclosure list."""

    header = (
        f"{'Conc':>5} {'Deployment':<14} {'Out tok/s':>10} "
        f"{'TTFT ms':>9} {'TPOT ms':>9} {'Lat ms':>9} "
        f"{'Rounds':>7} {'OK':>3}"
    )

    lines = [header, "-" * len(header)]

    for level in concurrency_levels(records):

        for record in records:

            group = record.group(level)

            if group is None:
                continue

            lines.append(
                f"{level:>5} {record.deployment:<14} "
                f"{_number(group, 'output_tokens_per_second'):>10} "
                f"{_number(group, 'ttft_mean_ms', 1):>9} "
                f"{_number(group, 'tpot_mean_ms', 1):>9} "
                f"{_number(group, 'latency_mean_ms', 0):>9} "
                f"{group.get('rounds', '?'):>7} "
                f"{group.get('successful_requests', '?')}/{group.get('total_requests', '?')}"
            )

    lines.append("")

    lines.append("sources:")

    for record in records:

        lines.append(
            f"  {record.name} | {record.folder.name} | "
            f"{record.provider} | {record.model} | "
            f"parallel {record.server_parallel or 'unknown'} | "
            f"{record.gpu or 'unknown GPU'} | "
            f"driver {record.driver or 'unknown'}"
        )

    notes = disclosable_differences(records)

    lines.append("")

    if notes:

        lines.append("not directly comparable:")

        lines.extend(f"  - {note}" for note in notes)

    else:

        lines.append("controlled fields match")

    return "\n".join(lines)
