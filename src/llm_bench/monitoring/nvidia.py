import csv
import math
import subprocess

from llm_bench.monitoring.models import GPUSample


# NVIDIA GPU query fields
FIELDS = (
    "timestamp",
    "index",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
    "clocks.current.graphics",
    "clocks.current.memory",
)


def _number(value, convert):
    """Convert a numeric field or return None if unavailable."""

    if value in {"", "N/A", "n/a", "[N/A]", "[Not Supported]", "[Unknown Error]"}:
        return None

    try:
        number = convert(value)
    except ValueError:
        return None
    if isinstance(number, float) and not math.isfinite(number):
        return None
    return number


def parse_gpu_csv(text: str) -> list[GPUSample]:
    """Parse NVIDIA GPU CSV output into GPU samples."""

    samples = []

    for row in csv.reader(text.splitlines(), skipinitialspace=True):

        # Ignore empty lines
        if not row:
            continue

        # Validate column count
        if len(row) != len(FIELDS):
            raise ValueError(
                f"Expected {len(FIELDS)} fields, got {len(row)}"
            )

        # Remove surrounding whitespace
        values = [value.strip() for value in row]

        if not values[0]:
            raise ValueError("Missing GPU timestamp")

        # Build GPU sample
        samples.append(GPUSample(
            timestamp=values[0],
            gpu_index=int(values[1]),
            memory_total_mib=_number(values[2], int),
            memory_used_mib=_number(values[3], int),
            memory_free_mib=_number(values[4], int),
            utilization_pct=_number(values[5], int),
            temperature_c=_number(values[6], int),
            power_w=_number(values[7], float),
            graphics_clock_mhz=_number(values[8], int),
            memory_clock_mhz=_number(values[9], int),
        ))

    return samples


def collect_gpu_samples(
    timeout_s: float = 10,
) -> list[GPUSample]:
    """Read one snapshot from all visible NVIDIA GPUs."""

    command = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=True,
    )

    return parse_gpu_csv(result.stdout)
