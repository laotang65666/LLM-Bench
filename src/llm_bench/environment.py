import csv
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime

import httpx

from .client import versioned_path


# Static per-GPU fields captured once per sweep
GPU_FIELDS = (
    "name",
    "driver_version",
    "memory.total",
    "temperature.gpu",
    "power.limit",
    "clocks.max.sm",
    "compute_cap",
)

# Service endpoints that describe what is deployed, never trigger inference
PROBE_PATHS = {
    "ollama": {
        "models": "/api/tags",
        "resident": "/api/ps",
    },
    "openai": {
        "models": "/v1/models",
    },
}


@dataclass(frozen=True, kw_only=True)
class EnvironmentSnapshot:
    """What the machine and the service looked like at one moment."""

    captured_at: str
    python: str
    platform: dict
    host: dict
    gpus: list[dict]
    service: dict
    notes: list[str] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _host_info() -> tuple[dict, list[str]]:
    """Host load baseline, with psutil used only when installed."""

    info = {
        "cpu_count": os.cpu_count(),
        "psutil": False,
    }

    notes = []

    try:

        import psutil

    except ImportError:

        notes.append("psutil is not installed; host load is unavailable")

        return info, notes

    memory = psutil.virtual_memory()

    info.update({
        "psutil": True,
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_total_mib": round(memory.total / 2**20),
        "memory_used_mib": round(
            (memory.total - memory.available) / 2**20
        ),
    })

    return info, notes


# Cells nvidia-smi uses to mean "no value"
MISSING_CELLS = {
    "",
    "N/A",
    "n/a",
    "[N/A]",
    "[Not Supported]",
    "[Unknown Error]",
}

# Fields kept verbatim because they identify the device rather than measure it
TEXT_FIELDS = {"name", "driver_version"}


def _cell(field_name: str, value: str):
    """Normalize one nvidia-smi cell: missing becomes None, zero stays zero."""

    text = value.strip()

    if text in MISSING_CELLS:

        return None

    if field_name in TEXT_FIELDS:

        return text

    try:

        number = float(text)

    except ValueError:

        # Anything unparsable is kept so the anomaly stays visible
        return text

    return int(number) if number.is_integer() else number


def _gpu_info(timeout_s: float = 10) -> tuple[list[dict], list[str]]:
    """Static GPU information, or a recorded reason why it is missing."""

    command = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(GPU_FIELDS),
        "--format=csv,noheader,nounits",
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )

    except (OSError, subprocess.SubprocessError) as error:

        return [{"error": type(error).__name__}], [
            f"nvidia-smi failed: {type(error).__name__}"
        ]

    gpus = []

    for row in csv.reader(
        result.stdout.splitlines(),
        skipinitialspace=True,
    ):

        if not row:
            continue

        values = [value.strip() for value in row]

        if len(values) != len(GPU_FIELDS):

            return [{"error": "unexpected nvidia-smi output"}], [
                "nvidia-smi returned an unexpected column count"
            ]

        gpus.append({
            field_name: _cell(field_name, value)
            for field_name, value in zip(GPU_FIELDS, values)
        })

    return gpus, []


def capture_environment(
    service: dict | None = None,
) -> EnvironmentSnapshot:
    """
    Capture the machine and service state for one sweep.

    The snapshot is taken before and after a sweep, so a change in driver,
    resident model or host load between the two is visible in the results
    instead of being assumed away.
    """

    host, notes = _host_info()

    gpus, gpu_notes = _gpu_info()

    notes.extend(gpu_notes)

    return EnvironmentSnapshot(
        captured_at=_now_iso(),
        python=sys.version.split()[0],
        platform={
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        host=host,
        gpus=gpus,
        service=service or {},
        notes=notes,
    )


def _model_names(payload) -> list[str]:
    """Extract model identifiers from an Ollama or OpenAI listing."""

    if not isinstance(payload, dict):
        return []

    entries = payload.get("models") or payload.get("data") or []

    if not isinstance(entries, list):
        return []

    names = []

    for entry in entries:

        if not isinstance(entry, dict):
            continue

        name = entry.get("name") or entry.get("id")

        if isinstance(name, str):
            names.append(name)

    return names


async def probe_service(
    client: httpx.AsyncClient,
    provider: str,
    timeout_s: float = 5.0,
) -> dict:
    """
    Ask a deployed service what it is serving.

    Only light queries that never trigger inference are used. A failure is
    recorded rather than raised, so a sweep can still report why the service
    looked wrong.
    """

    result = {
        "provider": provider,
        "reachable": False,
    }

    for key, path in PROBE_PATHS.get(provider, {}).items():

        # A base URL that already ends with /v1 must not get a second one
        target = versioned_path(str(client.base_url), path)

        try:

            response = await client.get(
                target,
                timeout=timeout_s,
            )

            response.raise_for_status()

            payload = response.json()

        except (httpx.HTTPError, ValueError) as error:

            result[f"{key}_error"] = type(error).__name__

            continue

        result[key] = _model_names(payload)

        result["reachable"] = True

    return result


def snapshot_data(snapshot: EnvironmentSnapshot) -> dict:
    """JSON-compatible view of one snapshot."""

    return asdict(snapshot)
