"""Load a sweep or startup configuration from a YAML file.

The design document writes its example configuration as nested YAML
(``service`` / ``workload`` / ``run`` / ``monitor``). This loader accepts that
shape as well as a flat one, so a file can be written the way the document
shows it without giving up the short form.
"""

from pathlib import Path

from .aggregate import SloTargets
from .matrix import MatrixConfig
from .startup import StartupConfig


class ConfigError(ValueError):
    """A configuration file exists but does not describe a valid run."""


def _load_yaml(path: Path) -> dict:
    """Read the file, with a clear message when PyYAML is missing."""

    try:

        import yaml

    except ImportError:  # pragma: no cover - depends on the environment

        raise ConfigError(
            'reading YAML needs PyYAML: pip install -e ".[yaml]"'
        ) from None

    try:

        text = Path(path).read_text(encoding="utf-8")

    except OSError as error:

        raise ConfigError(f"cannot read {path}: {error}") from None

    try:

        data = yaml.safe_load(text)

    except yaml.YAMLError as error:

        raise ConfigError(f"{path} is not valid YAML: {error}") from None

    if not isinstance(data, dict):

        raise ConfigError(f"{path} must contain a mapping at the top level")

    return data


def _first(value):
    """Accept a scalar or a one item list, as the document writes either."""

    if isinstance(value, (list, tuple)):

        if not value:

            return None

        return value[0]

    return value


def _slo(data) -> SloTargets | None:
    """Build objectives from a mapping, or None when absent."""

    if data is None:

        return None

    if not isinstance(data, dict):

        raise ConfigError("slo must be a mapping with ttft_ms and tpot_ms")

    unknown = set(data) - {"ttft_ms", "tpot_ms", "success_rate"}

    if unknown:

        raise ConfigError(
            "slo has unknown keys: " + ", ".join(sorted(unknown))
        )

    try:

        return SloTargets(
            ttft_ms=float(data["ttft_ms"]),
            tpot_ms=float(data["tpot_ms"]),
            success_rate=float(data.get("success_rate", 0.99)),
        )

    except KeyError as error:

        raise ConfigError(f"slo is missing {error.args[0]}") from None

    except (TypeError, ValueError) as error:

        raise ConfigError(f"slo is invalid: {error}") from None


def _flatten(data: dict) -> dict:
    """
    Merge the documented nesting into one flat mapping.

    Later sources win, so a value written at the top level overrides the same
    value inside ``service`` or ``run``.
    """

    flat = {}

    service = data.get("service") or {}

    if isinstance(service, dict):

        for key in ("provider", "model", "deployment"):
            if key in service:
                flat[key] = service[key]

        if "server_parallel" in service:
            flat["server_parallel"] = service["server_parallel"]

    workload = data.get("workload") or {}

    if isinstance(workload, dict):

        if "prompt" in workload:
            flat["prompt"] = workload["prompt"]

        elif "prompts" in workload:

            prompt = _first(workload["prompts"])

            if prompt is not None:
                flat["prompt"] = prompt

        if "max_tokens" in workload:
            flat["max_tokens"] = workload["max_tokens"]

        elif "max_output_tokens" in workload:

            tokens = _first(workload["max_output_tokens"])

            if tokens is not None:
                flat["max_tokens"] = tokens

        if "temperature" in workload:
            flat["temperature"] = workload["temperature"]

    run = data.get("run") or {}

    if isinstance(run, dict):

        for key in (
            "concurrency",
            "repeats",
            "requests_per_round",
            "warmup_per_round",
            "timeout_s",
            "rotate",
        ):
            if key in run:
                flat[key] = run[key]

    monitor = data.get("monitor") or {}

    if isinstance(monitor, dict):

        if "gpu_interval_s" in monitor:
            flat["gpu_interval_s"] = monitor["gpu_interval_s"]

        elif "interval_ms" in monitor:
            flat["gpu_interval_s"] = float(monitor["interval_ms"]) / 1000

    # Top level wins over the nested blocks
    for key, value in data.items():

        if key in {"service", "workload", "run", "monitor", "slo", "startup"}:
            continue

        flat[key] = value

    return flat


def load_matrix_config(path: Path) -> tuple[MatrixConfig, str | None]:
    """
    Read a sweep configuration.

    Returns:
        The configuration and the service address it asks for, if any.

    Raises:
        ConfigError: If the file cannot be read or does not validate.
    """

    data = _load_yaml(path)

    flat = _flatten(data)

    base_url = None

    service = data.get("service")

    if isinstance(service, dict):

        base_url = service.get("base_url")

    if base_url is None:

        base_url = flat.pop("base_url", None)

    else:

        flat.pop("base_url", None)

    slo = _slo(flat.pop("slo", data.get("slo")))

    known = {
        "name",
        "model",
        "prompt",
        "provider",
        "deployment",
        "server_parallel",
        "concurrency",
        "repeats",
        "requests_per_round",
        "warmup_per_round",
        "max_tokens",
        "temperature",
        "timeout_s",
        "gpu_interval_s",
        "rotate",
    }

    unknown = set(flat) - known

    if unknown:

        raise ConfigError(
            "unknown keys: " + ", ".join(sorted(unknown))
        )

    try:

        config = MatrixConfig(slo=slo, **flat)

    except TypeError as error:

        raise ConfigError(f"missing required field: {error}") from None

    except ValueError as error:

        raise ConfigError(str(error)) from None

    return config, base_url


def load_startup_config(path: Path) -> tuple[StartupConfig, str | None]:
    """Read a startup measurement configuration."""

    data = _load_yaml(path)

    flat = _flatten(data)

    base_url = flat.pop("base_url", None)

    service = data.get("service")

    if isinstance(service, dict) and service.get("base_url"):

        base_url = service["base_url"]

    flat.pop("startup", None)

    workflow = data.get("startup") or {}

    if isinstance(workflow, dict):

        for key, value in workflow.items():

            flat[key] = value

    known = {
        "model",
        "prompt",
        "provider",
        "deployment",
        "max_tokens",
        "temperature",
        "poll_interval_s",
        "ready_timeout_s",
        "timeout_s",
        "unload_first",
        "unload_timeout_s",
    }

    unknown = set(flat) - known

    if unknown:

        raise ConfigError(
            "unknown keys: " + ", ".join(sorted(unknown))
        )

    try:

        config = StartupConfig(**flat)

    except TypeError as error:

        raise ConfigError(f"missing required field: {error}") from None

    except ValueError as error:

        raise ConfigError(str(error)) from None

    return config, base_url
