import argparse
import asyncio
from pathlib import Path

import httpx

from .aggregate import SloTargets
from .compare import format_comparison, load_sweep
from .config_file import (
    ConfigError,
    load_matrix_config,
    load_startup_config,
)
from .matrix import (
    MatrixConfig,
    plan_text,
    run_matrix,
)
from .startup import StartupConfig, measure_startup
from .storage import save_matrix, save_startup

# Default service address for each protocol
DEFAULT_URLS = {
    "ollama": "http://127.0.0.1:11434",
    "openai": "http://127.0.0.1:8000",
}


def _levels(text: str) -> tuple[int, ...]:
    """Parse a comma separated concurrency list."""

    try:

        levels = tuple(
            int(part) for part in text.split(",")
            if part.strip()
        )

    except ValueError:

        raise argparse.ArgumentTypeError(
            "concurrency must look like 1,2,4"
        ) from None

    if not levels:

        raise argparse.ArgumentTypeError(
            "concurrency must list at least one level"
        )

    return levels


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="llm_bench",
        description="Run a concurrency sweep against a deployed service.",
    )

    parser.add_argument(
        "action",
        choices=(
            "launch",
            "serve",
            "preview",
            "run",
            "startup",
            "compare",
        ),
        help="launch starts the service and the interface together; the "
        "rest do one job each",
    )

    parser.add_argument(
        "folders",
        nargs="*",
        metavar="SWEEP_DIR",
        help="Saved sweep directories, used by the compare action.",
    )

    parser.add_argument(
        "--config",
        default=None,
        help="YAML file describing the run; when given, the run flags "
        "below are ignored.",
    )

    parser.add_argument("--name", default="local-sweep")

    parser.add_argument(
        "--provider",
        choices=tuple(DEFAULT_URLS),
        default="ollama",
    )

    parser.add_argument(
        "--base-url",
        default=None,
        help="Service root URL. Defaults to the local port of the provider.",
    )

    parser.add_argument(
        "--deployment",
        default="local",
        help="Deployment label, for example host or docker-bridge.",
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:7b-instruct-q4_K_M",
    )

    parser.add_argument(
        "--prompt",
        default="请用300字左右介绍计算机操作系统的主要功能。",
    )

    parser.add_argument(
        "--concurrency",
        type=_levels,
        default=(1,),
        help="Comma separated levels, for example 1,2,4,8,16.",
    )

    parser.add_argument("--repeats", type=int, default=1)

    parser.add_argument("--requests", type=int, default=6)

    parser.add_argument("--warmup", type=int, default=1)

    parser.add_argument("--max-tokens", type=int, default=256)

    parser.add_argument("--temperature", type=float, default=0.0)

    parser.add_argument("--timeout", type=float, default=180.0)

    parser.add_argument("--gpu-interval", type=float, default=1.0)

    parser.add_argument(
        "--no-rotate",
        action="store_true",
        help="Keep the concurrency order identical in every repeat.",
    )

    parser.add_argument(
        "--results",
        default="results",
        help="Directory that receives the result folder.",
    )

    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        dest="poll_interval",
        help="Seconds between readiness probes.",
    )

    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=300.0,
        dest="ready_timeout",
        help="Seconds to wait for the service to answer.",
    )

    parser.add_argument(
        "--unload-first",
        action="store_true",
        dest="unload_first",
        help="Release the model first so the next request pays a cold load.",
    )

    parser.add_argument(
        "--ttft-slo",
        type=float,
        default=None,
        help="Goodput objective: maximum acceptable TTFT in ms.",
    )

    parser.add_argument(
        "--tpot-slo",
        type=float,
        default=None,
        help="Goodput objective: maximum acceptable TPOT in ms/token.",
    )

    parser.add_argument(
        "--success-slo",
        type=float,
        default=0.99,
        help="Group level success floor for goodput, 0-1.",
    )

    parser.add_argument(
        "--server-parallel",
        type=int,
        default=None,
        dest="server_parallel",
        help="Declared server side parallelism, e.g. OLLAMA_NUM_PARALLEL. "
        "Recorded with the results because it decides whether client "
        "concurrency means queueing or batching.",
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for the serve action.",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8123,
        help="Bind port for the interface.",
    )

    parser.add_argument(
        "--ollama-port",
        type=int,
        default=11434,
        dest="ollama_port",
        help="Port the inference service listens on.",
    )

    parser.add_argument(
        "--models-dir",
        default=None,
        dest="models_dir",
        help="OLLAMA_MODELS to give a service this command starts, for "
        "example E:/LLM-Lab/models/ollama.",
    )

    parser.add_argument(
        "--parallel",
        type=int,
        default=None,
        help="OLLAMA_NUM_PARALLEL for a service this command starts.",
    )

    parser.add_argument(
        "--no-ollama",
        action="store_true",
        dest="no_ollama",
        help="Never start the inference service yourself.",
    )

    parser.add_argument(
        "--no-browser",
        action="store_true",
        dest="no_browser",
        help="Do not open a browser window.",
    )

    return parser


def build_config(args) -> MatrixConfig:

    if getattr(args, "config", None):

        try:

            config, base_url = load_matrix_config(Path(args.config))

        except ConfigError as error:

            raise ValueError(str(error)) from None

        if base_url and not args.base_url:

            args.base_url = base_url

        return config

    slo = None

    if args.ttft_slo is not None or args.tpot_slo is not None:

        if args.ttft_slo is None or args.tpot_slo is None:

            raise ValueError(
                "goodput needs both --ttft-slo and --tpot-slo"
            )

        slo = SloTargets(
            ttft_ms=args.ttft_slo,
            tpot_ms=args.tpot_slo,
            success_rate=args.success_slo,
        )

    return MatrixConfig(
        name=args.name,
        model=args.model,
        prompt=args.prompt,
        provider=args.provider,
        deployment=args.deployment,
        server_parallel=args.server_parallel,
        concurrency=args.concurrency,
        repeats=args.repeats,
        requests_per_round=args.requests,
        warmup_per_round=args.warmup,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_s=args.timeout,
        gpu_interval_s=args.gpu_interval,
        rotate=not args.no_rotate,
        slo=slo,
    )


def format_groups(summary) -> str:
    """Render the per-concurrency aggregate as a fixed-width table."""

    def number(value, digits=2):

        return "N/A" if value is None else f"{value:.{digits}f}"

    header = (
        f"{'Conc':>5} {'Rounds':>7} {'Success':>9} "
        f"{'Out tok/s':>11} {'TTFT ms':>10} "
        f"{'TPOT ms':>9} {'Lat ms':>10} {'goodput':>9}"
    )

    lines = [header, "-" * len(header)]

    for group in summary.groups:

        useful = (
            number(group.goodput.tokens_per_second.median)
            if group.goodput is not None
            else "—"
        )

        lines.append(
            f"{group.concurrency:>5} {group.rounds:>7} "
            f"{number(group.success_rate, 3):>9} "
            f"{number(group.output_tokens_per_second.median):>11} "
            f"{number(group.ttft_mean_ms.median):>10} "
            f"{number(group.tpot_mean_ms.median):>9} "
            f"{number(group.latency_mean_ms.median):>10} "
            f"{useful:>9}"
        )

    return "\n".join(lines)


async def run(args, config: MatrixConfig):

    base_url = args.base_url or DEFAULT_URLS[config.provider]

    print(plan_text(config))
    print()
    print(f"service: {base_url}")
    print("running...")

    async with httpx.AsyncClient(
        base_url=base_url,
        trust_env=False,
    ) as client:

        result = await run_matrix(client, config)

    folder = save_matrix(result, args.results)

    summary = result.summary

    print()
    print(format_groups(summary))

    print("\n----- Saved Results -----")
    print(folder.resolve())

    if summary.successful_requests != summary.total_requests:

        print(
            f"failed requests: "
            f"{summary.total_requests - summary.successful_requests}"
        )

        raise SystemExit(1)

    return folder


def main(argv=None) -> int:

    args = build_parser().parse_args(argv)

    if args.action == "compare":

        return compare_sweeps(args)

    if args.action == "startup":

        return run_startup(args)

    if args.action == "serve":

        return serve(args)

    if args.action == "launch":

        return run_launch(args)

    try:

        config = build_config(args)

    except ValueError as error:

        raise SystemExit(f"invalid configuration: {error}") from None

    if args.action == "preview":

        print(plan_text(config))

        return 0

    asyncio.run(run(args, config))

    return 0


def run_launch(args) -> int:
    """Start the service and the interface together."""

    try:

        import uvicorn  # noqa: F401

    except ImportError:

        raise SystemExit(
            'launch needs extra packages: pip install -e ".[api]"'
        ) from None

    from .api import create_app
    from .launcher import LauncherConfig, launch

    results_dir = Path(args.results)

    config = LauncherConfig(
        host=args.host,
        port=args.port,
        ollama_port=args.ollama_port,
        models_dir=Path(args.models_dir) if args.models_dir else None,
        parallel=args.parallel,
        start_ollama=not args.no_ollama,
        model=args.model,
        open_browser=not args.no_browser,
        results_dir=results_dir,
    )

    app = create_app(results_dir=results_dir)

    def serve():

        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
        )

    return launch(config, serve=serve)


def serve(args) -> int:
    """Run the HTTP API with uvicorn."""

    try:

        import uvicorn

    except ImportError:

        raise SystemExit(
            'the API needs extra packages: pip install -e ".[api]"'
        ) from None

    from .api import create_app

    app = create_app(results_dir=Path(args.results))

    uvicorn.run(app, host=args.host, port=args.port)

    return 0


def compare_sweeps(args) -> int:
    """Print the comparison table for the given sweep directories."""

    if not args.folders:

        raise SystemExit(
            "compare needs at least one sweep directory"
        )

    try:

        records = [
            load_sweep(Path(folder))
            for folder in args.folders
        ]

    except ValueError as error:

        raise SystemExit(f"invalid sweep: {error}") from None

    print(format_comparison(records))

    return 0


def format_startup(result) -> str:
    """Render one startup measurement as a fixed-width report."""

    def millis(value):

        return "N/A" if value is None else f"{value:.1f}"

    lines = [
        f"model: {result.config.model}",
        f"provider: {result.config.provider}",
        f"deployment: {result.config.deployment}",
        f"cold start: {result.cold}",
        "",
        f"{'unload':>10} {millis(None if result.unload_s is None else result.unload_s * 1000):>10} ms",
        f"{'ready':>10} {result.ready_s * 1000:>10.1f} ms",
        f"{'first tok':>10} {millis(result.first_token_ms):>10} ms",
        f"{'load':>10} {millis(result.load_ms):>10} ms",
        f"{'total':>10} {result.total_s * 1000:>10.1f} ms",
    ]

    if result.notes:

        lines.append("")

        lines.extend(f"  - {note}" for note in result.notes)

    return "\n".join(lines)


def run_startup(args) -> int:
    """Measure how long the service takes to answer and to load weights."""

    base_url = args.base_url or DEFAULT_URLS[args.provider]

    if getattr(args, "config", None):

        try:

            config, file_url = load_startup_config(Path(args.config))

        except ConfigError as error:

            raise SystemExit(f"invalid configuration: {error}") from None

        if file_url and not args.base_url:

            base_url = file_url

    else:

        try:

            config = StartupConfig(
                model=args.model,
                prompt=args.prompt,
                provider=args.provider,
                deployment=args.deployment,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                poll_interval_s=args.poll_interval,
                ready_timeout_s=args.ready_timeout,
                timeout_s=args.timeout,
                unload_first=args.unload_first,
            )

        except ValueError as error:

            raise SystemExit(f"invalid configuration: {error}") from None

    async def measure():

        async with httpx.AsyncClient(
            base_url=base_url,
            trust_env=False,
        ) as client:

            return await measure_startup(client, config)

    print(f"service: {base_url}")

    print("measuring startup...")

    try:

        result = asyncio.run(measure())

    except RuntimeError as error:

        raise SystemExit(str(error)) from None

    folder = save_startup(result, args.results)

    print()

    print(format_startup(result))

    print("\n----- Saved Results -----")

    print(folder.resolve())

    if result.request is not None and not result.request.success:

        raise SystemExit(1)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
