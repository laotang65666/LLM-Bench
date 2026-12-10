import asyncio
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .campaign import CampaignConfig, CampaignEntry, run_campaign
from .client import model_matches
from .compare import (
    concurrency_levels,
    describe_differences,
    disclosable_differences,
    format_comparison,
    load_sweep,
)
from .matrix import MatrixConfig, plan_rounds, run_matrix
from .environment import probe_service
from .report import render_report
from .startup import StartupConfig, measure_startup
from .storage import create_experiment_dir, save_startup
from .store import RunStore


DEFAULT_URLS = {
    "ollama": "http://127.0.0.1:11434",
    "openai": "http://127.0.0.1:8000",
}


class RunRequest(BaseModel):
    """What the caller asks the service to run."""

    kind: Literal["sweep", "startup", "campaign"]

    config: dict

    base_url: str | None = None

    # Ask the service whether it can serve the model before starting
    probe: bool = True

    name: str | None = Field(
        default=None,
        description="Display name, defaults to the configured name.",
    )


def build_config(kind: str, data: dict):
    """Turn a request payload into a validated configuration."""

    if kind == "sweep":

        return MatrixConfig(**data)

    if kind == "campaign":

        return CampaignConfig(**data)

    return StartupConfig(**data)


def rounds_for(kind: str, config) -> int:
    """How many rounds the caller should expect."""

    if kind == "sweep":

        return len(plan_rounds(config))

    if kind == "campaign":

        return config.total_rounds()

    return 1


def create_app(
    *,
    results_dir: Path = Path("results"),
    db_path: Path | None = None,
    client_factory=None,
) -> FastAPI:
    """
    Build the HTTP service around the same core the CLI uses.

    The service owns one run at a time: a benchmark and anything else that
    touches the same GPU must not overlap, or the numbers mean nothing.
    """

    results_dir = Path(results_dir)

    store = RunStore(db_path or results_dir / "runs.db")

    store.fail_stale("服务重启中断")

    app = FastAPI(title="LLM-Bench API", version="0.1.0")

    static_dir = Path(__file__).resolve().parent / "static"

    app.state.store = store

    app.state.results_dir = results_dir

    app.state.jobs: dict[str, asyncio.Event] = {}

    app.state.tasks: dict[str, asyncio.Task] = {}

    app.state.create_lock = asyncio.Lock()

    app.state.client_factory = client_factory

    def make_client(base_url: str):

        if app.state.client_factory is not None:

            return app.state.client_factory(base_url)

        return httpx.AsyncClient(
            base_url=base_url,
            trust_env=False,
        )

    async def execute(
        run_id: str,
        kind: str,
        config,
        base_url: str,
        stop: asyncio.Event,
    ) -> None:

        terminal_written = False

        campaign_parent: Path | None = None

        campaign_entries: list[CampaignEntry] = []

        sweep_folder: Path | None = None

        def record_partial(parent_cancelled: bool) -> Path | None:
            """Persist any finished campaign entries or partial sweep folder."""

            if kind == "campaign":

                if campaign_entries:

                    _register_campaign_entries(
                        store,
                        config,
                        campaign_entries,
                        parent_cancelled=parent_cancelled,
                    )

                return campaign_parent

            if (
                kind == "sweep"
                and sweep_folder is not None
                and (sweep_folder / "summary.json").is_file()
            ):

                return sweep_folder

            return None

        try:

            store.update(
                run_id,
                status="running",
                started_at=_now(),
            )

            def report(done, total):

                store.update(
                    run_id,
                    rounds_done=done,
                    rounds_total=total,
                )

            if kind == "campaign":

                def on_campaign_start(path: Path) -> None:

                    nonlocal campaign_parent

                    campaign_parent = path

                def on_campaign_entry(entry: CampaignEntry) -> None:

                    campaign_entries.append(entry)

                campaign = await run_campaign(
                    make_client,
                    config,
                    root=results_dir,
                    progress=report,
                    stop=stop,
                    on_start=on_campaign_start,
                    on_entry=on_campaign_entry,
                )

                folder = campaign.parent

                cancelled = campaign.cancelled

                _register_campaign_entries(
                    store,
                    config,
                    campaign.entries,
                    parent_cancelled=cancelled,
                )

            else:

                async with make_client(base_url) as client:

                    if kind == "sweep":

                        sweep_folder = create_experiment_dir(
                            results_dir,
                            prefix="sweep_",
                        )

                        await run_matrix(
                            client,
                            config,
                            progress=report,
                            stop=stop,
                            folder=sweep_folder,
                        )

                        folder = sweep_folder

                    else:

                        result = await measure_startup(client, config)

                        folder = save_startup(result, results_dir)

                cancelled = stop.is_set()

            store.update(
                run_id,
                status="cancelled" if cancelled else "completed",
                folder=str(folder),
                ended_at=_now(),
            )

            terminal_written = True

        except asyncio.CancelledError:

            partial_folder = record_partial(parent_cancelled=True)

            store.update(
                run_id,
                status="cancelled",
                folder=str(partial_folder) if partial_folder else None,
                ended_at=_now(),
                error="任务被取消",
            )

            terminal_written = True

            raise

        except Exception as error:  # noqa: BLE001 - reported to the caller

            partial_folder = record_partial(parent_cancelled=stop.is_set())

            store.update(
                run_id,
                status="failed",
                folder=str(partial_folder) if partial_folder else None,
                ended_at=_now(),
                error=f"{type(error).__name__}: {error}",
            )

            terminal_written = True

        finally:

            app.state.jobs.pop(run_id, None)

            if not terminal_written:

                store.update(
                    run_id,
                    status="failed",
                    ended_at=_now(),
                    error="任务异常中止",
                )

    if static_dir.is_dir():

        app.mount(
            "/static",
            StaticFiles(directory=static_dir),
            name="static",
        )

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            """Serve the single page interface."""

            return FileResponse(static_dir / "index.html")

    @app.post("/runs", status_code=201)
    async def create_run(payload: RunRequest) -> dict:
        """Create a run and start it immediately."""

        async with app.state.create_lock:

            if store.active() is not None:

                raise HTTPException(
                    status_code=409,
                    detail="another run is active; wait for it or stop it",
                )

            try:

                config = build_config(payload.kind, payload.config)

            except (TypeError, ValueError) as error:

                raise HTTPException(
                    status_code=422,
                    detail=f"invalid configuration: {error}",
                ) from None

            provider = getattr(config, "provider", "ollama")

            base_url = payload.base_url or DEFAULT_URLS.get(provider, "")

            if not base_url and payload.kind != "campaign":

                raise HTTPException(
                    status_code=422,
                    detail="base_url is required for this provider",
                )

            if payload.probe:

                if payload.kind == "campaign":

                    targets = [
                        (target.base_url, target.deployment)
                        for target in config.targets
                    ]

                else:

                    # One target: the label would only add noise to the message
                    targets = [(base_url, "")]

                for url, label in targets:

                    problem = await target_problem(
                        make_client,
                        provider,
                        url,
                        config.model,
                    )

                    if problem:

                        raise HTTPException(
                            status_code=422,
                            detail=(
                                f"{label}: {problem}" if label else problem
                            ),
                        )

            run_id = store.create(
                kind=payload.kind,
                name=(
                    payload.name
                    or getattr(config, "name", None)
                    or getattr(config, "model", "run")
                ),
                config=asdict_config(config),
                base_url=base_url,
                rounds_total=rounds_for(payload.kind, config),
            )

            stop = asyncio.Event()

            app.state.jobs[run_id] = stop

            task = asyncio.create_task(
                execute(run_id, payload.kind, config, base_url, stop)
            )

            app.state.tasks[run_id] = task

            task.add_done_callback(
                lambda _task, rid=run_id: app.state.tasks.pop(rid, None)
            )

            return store.get(run_id)

    @app.get("/runs")
    async def list_runs(limit: int = 50) -> list[dict]:
        """Recent runs, newest first."""

        clamped = max(1, min(limit, 500))

        return store.recent(clamped)

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> dict:
        """One run with its current state."""

        run = store.get(run_id)

        if run is None:

            raise HTTPException(status_code=404, detail="run not found")

        return run

    @app.post("/runs/{run_id}/stop")
    async def stop_run(run_id: str) -> dict:
        """Ask a running job to stop after the current round."""

        run = store.get(run_id)

        if run is None:

            raise HTTPException(status_code=404, detail="run not found")

        stop = app.state.jobs.get(run_id)

        if stop is None:

            raise HTTPException(
                status_code=409,
                detail=f"run is not active ({run['status']})",
            )

        stop.set()

        return {"id": run_id, "status": "stopping"}

    @app.get("/runs/{run_id}/summary")
    async def run_summary(run_id: str) -> dict:
        """The saved summary of a finished run."""

        run = store.get(run_id)

        if run is None:

            raise HTTPException(status_code=404, detail="run not found")

        if not run["folder"]:

            raise HTTPException(
                status_code=409,
                detail=f"run has no results yet ({run['status']})",
            )

        folder = Path(run["folder"])

        name = {
            "sweep": "summary.json",
            "startup": "startup.json",
        }.get(run["kind"], "campaign.json")

        path = folder / name

        if not path.is_file():

            raise HTTPException(
                status_code=404,
                detail=f"{name} is missing from {folder.name}",
            )

        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/runs/{run_id}/report")
    async def run_report(run_id: str) -> Response:
        """One self-contained HTML report, safe to mail or archive."""

        run = store.get(run_id)

        if run is None:

            raise HTTPException(status_code=404, detail="run not found")

        if run["kind"] == "campaign":

            raise HTTPException(
                status_code=422,
                detail="a campaign holds several sweeps; export one of its "
                "sweep folders, or compare them with /compare",
            )

        if not run["folder"]:

            raise HTTPException(
                status_code=409,
                detail=f"run has no results yet ({run['status']})",
            )

        folder = Path(run["folder"])

        summary_name = (
            "summary.json" if run["kind"] == "sweep" else "startup.json"
        )

        summary_path = folder / summary_name

        if not summary_path.is_file():

            raise HTTPException(
                status_code=404,
                detail=f"{summary_name} is missing from {folder.name}",
            )

        environment = {}

        environment_path = folder / "environment.json"

        if environment_path.is_file():

            environment = json.loads(
                environment_path.read_text(encoding="utf-8")
            )

        document = render_report(
            run=run,
            summary=json.loads(
                summary_path.read_text(encoding="utf-8")
            ),
            environment=environment,
        )

        return Response(
            content=document,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="report-{run_id}.html"'
                )
            },
        )

    @app.get("/compare")
    async def compare_runs(ids: str) -> dict:
        """Line up two or more finished sweeps, disclosing what differs."""

        requested = [
            part.strip() for part in ids.split(",") if part.strip()
        ]

        if len(requested) < 2:

            raise HTTPException(
                status_code=422,
                detail="compare needs at least two run ids",
            )

        records = []

        meta = []

        for run_id in requested:

            run = store.get(run_id)

            if run is None:

                raise HTTPException(
                    status_code=404,
                    detail=f"run {run_id} not found",
                )

            if run["kind"] != "sweep":

                raise HTTPException(
                    status_code=422,
                    detail=f"run {run_id} is not a sweep",
                )

            if not run["folder"]:

                raise HTTPException(
                    status_code=409,
                    detail=f"run {run_id} has no results yet",
                )

            try:

                record = load_sweep(Path(run["folder"]))

            except ValueError as error:

                raise HTTPException(
                    status_code=409,
                    detail=str(error),
                ) from None

            records.append(record)

            meta.append({
                "id": run_id,
                "name": run["name"],
                "deployment": record.deployment,
                "provider": record.provider,
                "server_parallel": record.server_parallel,
                "model": record.model,
                "gpu": record.gpu,
                "driver": record.driver,
            })

        rows = []

        for level in concurrency_levels(records):

            cells = []

            for run_id, record in zip(requested, records):

                group = record.group(level)

                if group is None:

                    cells.append({"id": run_id})

                    continue

                goodput = group.get("goodput") or {}

                cells.append({
                    "id": run_id,
                    "tps": _metric(group, "output_tokens_per_second"),
                    "ttft": _metric(group, "ttft_mean_ms"),
                    "tpot": _metric(group, "tpot_mean_ms"),
                    "latency": _metric(group, "latency_median_ms"),
                    "goodput": _metric(goodput, "tokens_per_second"),
                })

            rows.append({"concurrency": level, "cells": cells})

        return {
            "runs": meta,
            "differences": disclosable_differences(records),
            "notes_zh": _notes_zh(describe_differences(records)),
            "rows": rows,
            "text": format_comparison(records),
        }

    return app


# Field labels the interface shows; the CLI keeps its own English wording
FIELD_ZH = {
    "model": "模型",
    "provider": "协议",
    "max_tokens": "输出上限",
    "temperature": "温度",
    "requests_per_round": "每轮请求数",
    "warmup_per_round": "每轮预热次数",
    "prompt": "提示词",
    "gpu": "GPU",
    "driver": "驱动",
    "server_parallel": "服务端并行度",
}


def _notes_zh(items: list[dict]) -> list[str]:
    """Render the comparison disclosures for a Chinese speaking reader."""

    notes = []

    for item in items:

        label = FIELD_ZH.get(item["field"], item["field"])

        if item["kind"] == "differs":

            notes.append(f"{label}不一致：{'、'.join(item['values'])}")

        elif item["kind"] == "missing":

            notes.append(
                f"{label}在 {item['total']} 个任务里有 "
                f"{item['missing']} 个没有记录"
            )

        else:

            notes.append(
                "所有结果使用同一个部署标签，这次对比衡量的是重复性，"
                "不是部署之间的差异"
            )

    return notes


async def target_problem(
    make_client,
    provider: str,
    base_url: str,
    model: str,
    timeout_s: float = 4.0,
) -> str | None:
    """
    Ask a service whether it can serve this model before a run starts.

    A missing model fails on the first request anyway; asking first turns a
    failed run into one clear message, and names the models that are there.

    Returns:
        A human readable problem, or None when the service looks usable.
    """

    async with make_client(base_url) as client:

        probe = await probe_service(client, provider, timeout_s=timeout_s)

    if not probe.get("reachable"):

        reason = probe.get("models_error") or "连接失败"

        return f"{base_url} 没有应答（{reason}）"

    names = probe.get("models") or []

    if not names:

        return f"{base_url} 上没有任何模型"

    # Ollama omits the implicit ":latest" tag, so compare the bare names
    if model_matches(model, names):

        return None

    return (
        f"{base_url} 上没有 {model}；现有：{', '.join(names)}。"
        "如果是自己起的 Ollama，检查 OLLAMA_MODELS 是否指向权重目录"
    )


def _metric(group: dict, name: str):
    """Read one median out of an aggregated group."""

    metric = group.get(name)

    if not isinstance(metric, dict):

        return None

    value = metric.get("median")

    return value if isinstance(value, (int, float)) else None


def _now() -> str:
    """Local time with an explicit offset, matching the rest of the files."""

    return datetime.now().astimezone().isoformat()


def asdict_config(config) -> dict:
    """JSON-compatible configuration, nested objectives included."""

    return asdict(config)


def _register_campaign_entries(
    store: RunStore,
    config: CampaignConfig,
    entries: list[CampaignEntry],
    *,
    parent_cancelled: bool,
) -> None:
    """Index finished campaign targets as individual sweep runs."""

    for entry in entries:

        matrix_config = config.matrix_config(entry.target)

        planned = len(plan_rounds(matrix_config))

        done = len(entry.result.rounds)

        child_cancelled = done < planned or parent_cancelled

        child = store.create(
            kind="sweep",
            name=entry.result.config.name,
            config=asdict_config(matrix_config),
            base_url=entry.target.base_url,
            rounds_total=planned,
        )

        store.update(
            child,
            status="cancelled" if child_cancelled else "completed",
            started_at=entry.result.started_at,
            ended_at=entry.result.ended_at,
            rounds_done=done,
            rounds_total=planned,
            folder=str(entry.folder),
        )
