import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
import pytest

from llm_bench.api import create_app
from llm_bench.store import RunStore


MODEL = "qwen2.5:7b"


class Stream(httpx.AsyncByteStream):
    def __init__(self, delay):

        self.delay = delay

    async def __aiter__(self):

        if self.delay:

            await asyncio.sleep(self.delay)

        yield b'{"response":"A","done":false}\n'

        yield (
            b'{"response":"B","done":true,"eval_count":2,'
            b'"prompt_eval_count":3,"load_duration":0,'
            b'"total_duration":2000000,"prompt_eval_duration":1000000,'
            b'"eval_duration":900000}\n'
        )


def make_handler(delay=0.0):

    calls = {"n": 0}

    def handler(request):

        path = request.url.path

        if path == "/api/tags":

            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        if path == "/api/ps":

            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        calls["n"] += 1

        return httpx.Response(200, stream=Stream(delay))

    return handler


@pytest.fixture
def app(tmp_path, monkeypatch):

    # Keep the tests off the real GPU and the real machine probes
    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    monkeypatch.setattr(
        "llm_bench.startup.capture_environment",
        lambda service=None: None,
    )

    handler = make_handler()

    return create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
        ),
    )


async def call(app, method, path, **kwargs):

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        return await client.request(method, path, **kwargs)


async def wait_for(app, run_id, statuses, timeout=5.0):

    deadline = asyncio.get_running_loop().time() + timeout

    while asyncio.get_running_loop().time() < deadline:

        response = await call(app, "GET", f"/runs/{run_id}")

        if response.json()["status"] in statuses:

            return response.json()

        await asyncio.sleep(0.02)

    raise AssertionError(
        f"run {run_id} never reached {statuses}: "
        f"{response.json()['status']}"
    )


def sweep_config(**overrides):

    data = {
        "name": "api-test",
        "model": MODEL,
        "prompt": "hello",
        "concurrency": (1,),
        "repeats": 1,
        "requests_per_round": 1,
        "warmup_per_round": 0,
        "gpu_interval_s": 60.0,
    }

    data.update(overrides)

    return data


def test_create_and_complete_sweep(app, tmp_path):

    async def run():

        response = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        assert response.status_code == 201

        created = response.json()

        assert created["status"] in ("queued", "running")

        done = await wait_for(app, created["id"], {"completed"})

        summary = await call(app, "GET", f"/runs/{created['id']}/summary")

        return created, done, summary

    created, done, summary = asyncio.run(run())

    assert done["rounds_done"] == 1

    assert done["rounds_total"] == 1

    assert Path(done["folder"]).is_dir()

    body = summary.json()

    assert body["groups"][0]["concurrency"] == 1

    assert body["total_requests"] == 1

    # The run folder holds the usual sweep artifacts
    folder = Path(done["folder"])

    for name in ("config.json", "rounds.json", "summary.json", "gpu.csv"):

        assert (folder / name).is_file()


def test_invalid_config_is_rejected(app):

    async def run():

        return await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(concurrency=()),
                "base_url": "http://stub",
            },
        )

    response = asyncio.run(run())

    assert response.status_code == 422

    assert "concurrency" in response.json()["detail"]


def test_one_run_at_a_time(app, tmp_path, monkeypatch):

    monkeypatch.setattr(
        app.state,
        "client_factory",
        lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler(delay=0.2)),
        ),
    )

    async def run():

        first = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        second = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        run_id = first.json()["id"]

        await call(app, "POST", f"/runs/{run_id}/stop")

        return second, await wait_for(app, run_id, {"cancelled", "completed"})

    second, finished = asyncio.run(run())

    assert second.status_code == 409

    # Only one round was planned, so stopping either cancels or lets it finish
    assert finished["status"] in ("cancelled", "completed")


def test_stop_keeps_partial_results(app, tmp_path, monkeypatch):

    monkeypatch.setattr(
        app.state,
        "client_factory",
        lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler(delay=0.1)),
        ),
    )

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(repeats=6),
                "base_url": "http://stub",
            },
        )

        run_id = created.json()["id"]

        await asyncio.sleep(0.25)

        stopped = await call(app, "POST", f"/runs/{run_id}/stop")

        assert stopped.status_code == 200

        return await wait_for(app, run_id, {"cancelled", "completed"})

    finished = asyncio.run(run())

    assert finished["status"] == "cancelled"

    assert 0 < finished["rounds_done"] < finished["rounds_total"]

    # Partial results are still written to disk
    folder = Path(finished["folder"])

    rounds = json.loads(
        (folder / "rounds.json").read_text(encoding="utf-8")
    )

    assert len(rounds["rounds"]) == finished["rounds_done"]


def test_startup_run(app):

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "startup",
                "config": {
                    "model": MODEL,
                    "prompt": "hello",
                    "poll_interval_s": 0.01,
                    "ready_timeout_s": 1.0,
                },
                "base_url": "http://stub",
            },
        )

        assert created.status_code == 201

        done = await wait_for(app, created.json()["id"], {"completed"})

        summary = await call(
            app,
            "GET",
            f"/runs/{created.json()['id']}/summary",
        )

        return done, summary

    done, summary = asyncio.run(run())

    body = summary.json()

    assert body["cold"] is False

    assert body["load_ms"] == 0.0

    assert Path(done["folder"], "startup.json").is_file()


def test_unknown_run(app):

    async def run():

        return await call(app, "GET", "/runs/does-not-exist")

    assert asyncio.run(run()).status_code == 404


def test_list_runs(app):

    async def run():

        await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        listing = await call(app, "GET", "/runs")

        return listing.json()

    runs = asyncio.run(run())

    assert len(runs) == 1

    assert runs[0]["kind"] == "sweep"


def test_store_round_trip(tmp_path):

    store = RunStore(tmp_path / "runs.db")

    run_id = store.create(
        kind="sweep",
        name="demo",
        config={"model": MODEL},
        base_url="http://stub",
        rounds_total=4,
    )

    assert store.get(run_id)["status"] == "queued"

    assert store.active()["id"] == run_id

    store.update(run_id, status="completed", rounds_done=4)

    assert store.get(run_id)["rounds_done"] == 4

    assert store.active() is None

    # Unknown columns are ignored rather than executed
    store.update(run_id, not_a_column=1)

    assert store.get(run_id)["rounds_done"] == 4

    assert store.recent()[0]["id"] == run_id

def test_index_page_is_served(app):

    async def run():

        page = await call(app, "GET", "/")

        script = await call(app, "GET", "/static/echarts.min.js")

        return page, script

    page, script = asyncio.run(run())

    assert page.status_code == 200

    assert "text/html" in page.headers["content-type"]

    # The form and the chart container are the parts a user touches
    assert "LLM-Bench" in page.text

    assert 'id="concurrency"' in page.text

    assert "echarts" in page.text

    # ECharts is served locally so the page works without a CDN
    assert script.status_code == 200

    assert len(script.content) > 100_000

def test_report_is_self_contained(app, tmp_path):

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        await wait_for(app, created.json()["id"], {"completed"})

        return await call(
            app,
            "GET",
            f"/runs/{created.json()['id']}/report",
        )

    response = asyncio.run(run())

    assert response.status_code == 200

    assert "text/html" in response.headers["content-type"]

    assert "attachment" in response.headers["content-disposition"]

    body = response.text

    # No external references: it must open from a mail attachment
    assert "<script" not in body

    assert 'src="http' not in body

    assert 'href="http' not in body

    # Inline SVG carries the charts
    assert "<svg" in body

    assert "各并发档位" in body

    assert "测量条件" in body


def test_static_assets_are_served(app):
    """The page is useless if a packaged asset stops being served."""

    async def run():

        css = await call(app, "GET", "/static/ef/endfield.css")

        script = await call(app, "GET", "/static/ef/fx.js")

        font = await call(app, "GET", "/static/ef/fonts/Saira.ttf")

        return css, script, font

    css, script, font = asyncio.run(run())

    assert css.status_code == 200

    assert script.status_code == 200

    assert font.status_code == 200

    assert len(css.content) > 1000

    assert len(font.content) > 100_000


def test_compare_endpoint(app):

    async def run():

        first = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(name="a", deployment="host"),
                "base_url": "http://stub",
            },
        )

        await wait_for(app, first.json()["id"], {"completed"})

        second = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(
                    name="b",
                    deployment="docker-bridge",
                    server_parallel=2,
                ),
                "base_url": "http://stub",
            },
        )

        await wait_for(app, second.json()["id"], {"completed"})

        ids = f"{first.json()['id']},{second.json()['id']}"

        return await call(app, "GET", f"/compare?ids={ids}")

    response = asyncio.run(run())

    assert response.status_code == 200

    body = response.json()

    assert [run["deployment"] for run in body["runs"]] == [
        "host",
        "docker-bridge",
    ]

    assert body["rows"][0]["concurrency"] == 1

    assert len(body["rows"][0]["cells"]) == 2

    # Differing server parallelism must be called out
    assert any("server parallelism" in note for note in body["differences"])


def test_compare_needs_two_ids(app):

    async def run():

        return await call(app, "GET", "/compare?ids=only-one")

    response = asyncio.run(run())

    assert response.status_code == 422


def test_compare_rejects_unknown_id(app):

    async def run():

        return await call(app, "GET", "/compare?ids=nope,nada")

    assert asyncio.run(run()).status_code == 404


def test_report_for_startup(app):

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "startup",
                "config": {
                    "model": MODEL,
                    "prompt": "hello",
                    "poll_interval_s": 0.01,
                    "ready_timeout_s": 1.0,
                },
                "base_url": "http://stub",
            },
        )

        await wait_for(app, created.json()["id"], {"completed"})

        return await call(
            app,
            "GET",
            f"/runs/{created.json()['id']}/report",
        )

    body = asyncio.run(run()).text

    assert "启动测量" in body

    assert "冷启动" in body

    # A startup report carries a ledger, not a concurrency table
    assert "各并发档位" not in body

def test_campaign_registers_each_target(app):

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "campaign",
                "config": {
                    "name": "matrix",
                    "model": MODEL,
                    "prompt": "hello",
                    "concurrency": (1,),
                    "repeats": 1,
                    "requests_per_round": 1,
                    "warmup_per_round": 0,
                    "targets": [
                        {"deployment": "host", "base_url": "http://a"},
                        {"deployment": "docker-host", "base_url": "http://b"},
                    ],
                },
            },
        )

        assert created.status_code == 201

        run_id = created.json()["id"]

        done = await wait_for(app, run_id, {"completed"})

        summary = await call(app, "GET", f"/runs/{run_id}/summary")

        listing = await call(app, "GET", "/runs")

        return created.json(), done, summary, listing.json()

    created, done, summary, runs = asyncio.run(run())

    assert created["rounds_total"] == 2

    assert done["rounds_done"] == 2

    manifest = summary.json()

    assert manifest["planned_rounds"] == 2

    assert [target["deployment"] for target in manifest["targets"]] == [
        "host",
        "docker-host",
    ]

    # The campaign plus one index row per target
    assert len(runs) == 3

    children = [run for run in runs if run["kind"] == "sweep"]

    assert len(children) == 2

    assert all(
        Path(child["folder"]).parent == Path(done["folder"])
        for child in children
    )


def test_campaign_needs_no_base_url(app):

    async def run():

        return await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "campaign",
                "config": {
                    "name": "matrix",
                    "model": MODEL,
                    "prompt": "hello",
                    "concurrency": (1,),
                    "repeats": 1,
                    "requests_per_round": 1,
                    "warmup_per_round": 0,
                    "targets": [{"deployment": "host", "base_url": "http://a"}],
                },
            },
        )

    assert asyncio.run(run()).status_code == 201


def test_campaign_report_is_refused(app):

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "campaign",
                "config": {
                    "name": "matrix",
                    "model": MODEL,
                    "prompt": "hello",
                    "concurrency": (1,),
                    "repeats": 1,
                    "requests_per_round": 1,
                    "warmup_per_round": 0,
                    "targets": [{"deployment": "host", "base_url": "http://a"}],
                },
            },
        )

        run_id = created.json()["id"]

        await wait_for(app, run_id, {"completed"})

        return await call(app, "GET", f"/runs/{run_id}/report")

    response = asyncio.run(run())

    assert response.status_code == 422

    assert "several sweeps" in response.json()["detail"]


def app_with_models(tmp_path, models):

    handler = make_handler()

    def tagged(request):

        if request.url.path == "/api/tags":

            return httpx.Response(
                200,
                json={"models": [{"name": name} for name in models]},
            )

        return handler(request)

    return create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(tagged),
        ),
    )


def test_missing_model_is_refused_before_the_run(tmp_path):
    """The service is up but lacks the model: say so instead of running."""

    app = app_with_models(tmp_path, ["bge-m3:latest"])

    async def run():

        return await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

    response = asyncio.run(run())

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert "qwen2.5:7b" in detail

    assert "bge-m3:latest" in detail

    assert "OLLAMA_MODELS" in detail


def test_probe_can_be_switched_off(tmp_path):

    app = app_with_models(tmp_path, ["someother:1b"])

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
                "probe": False,
            },
        )

        assert created.status_code == 201

        return await wait_for(
            app,
            created.json()["id"],
            {"completed", "failed"},
        )

    # The run is allowed to start and then fails on its own terms
    assert asyncio.run(run())["status"] in {"completed", "failed"}


def test_unreachable_service_is_refused(tmp_path):
    """No answer at all is also worth saying before a 45 round run."""

    def dead(request):

        raise httpx.ConnectError("refused", request=request)

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(dead),
        ),
    )

    async def run():

        return await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

    response = asyncio.run(run())

    assert response.status_code == 422

    assert "没有应答" in response.json()["detail"]


def test_concurrent_create_only_allows_one_run(tmp_path, monkeypatch):
    """Two concurrent POST /runs during a slow probe: one 201, one 409."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    probe_entered = asyncio.Event()
    release_probe = asyncio.Event()

    async def slow_probe(client, provider, timeout_s=5.0):
        probe_entered.set()
        await release_probe.wait()
        return {
            "provider": provider,
            "reachable": True,
            "models": [MODEL],
        }

    monkeypatch.setattr("llm_bench.api.probe_service", slow_probe)

    handler = make_handler(delay=0.1)

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
        ),
    )

    payload = {
        "kind": "sweep",
        "config": sweep_config(),
        "base_url": "http://stub",
    }

    async def run():

        first_task = asyncio.create_task(
            call(app, "POST", "/runs", json=payload)
        )

        await probe_entered.wait()

        second_task = asyncio.create_task(
            call(app, "POST", "/runs", json=payload)
        )

        await asyncio.sleep(0.05)

        release_probe.set()

        first, second = await asyncio.gather(first_task, second_task)

        run_id = first.json()["id"] if first.status_code == 201 else second.json()["id"]

        await wait_for(app, run_id, {"completed"})

        return first.status_code, second.status_code

    codes = asyncio.run(run())

    assert sorted(codes) == [201, 409]


def test_failed_probe_leaves_no_placeholder(tmp_path, monkeypatch):
    """A failing slow probe must not block subsequent submissions."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    should_fail = {"flag": True}

    async def flaky_probe(client, provider, timeout_s=5.0):
        await asyncio.sleep(0.05)
        if should_fail["flag"]:
            return {
                "provider": provider,
                "reachable": False,
                "models": [],
                "models_error": "down",
            }
        return {
            "provider": provider,
            "reachable": True,
            "models": [MODEL],
        }

    monkeypatch.setattr("llm_bench.api.probe_service", flaky_probe)

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler()),
        ),
    )

    payload = {
        "kind": "sweep",
        "config": sweep_config(),
        "base_url": "http://stub",
    }

    async def run():

        failed = await call(app, "POST", "/runs", json=payload)

        should_fail["flag"] = False

        succeeded = await call(app, "POST", "/runs", json=payload)

        await wait_for(app, succeeded.json()["id"], {"completed"})

        listing = await call(app, "GET", "/runs")

        return failed.status_code, succeeded.status_code, listing.json()

    failed_code, ok_code, runs = asyncio.run(run())

    assert failed_code == 422

    assert ok_code == 201

    assert len(runs) == 1


def test_restart_clears_stale_running_runs(tmp_path, monkeypatch):
    """Leftover queued/running runs from an old process are failed on startup."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    results_dir = tmp_path / "results"

    old_store = RunStore(results_dir / "runs.db")

    stale_running = old_store.create(
        kind="sweep",
        name="zombie-running",
        config=sweep_config(),
        base_url="http://stub",
        rounds_total=1,
    )
    old_store.update(stale_running, status="running")

    stale_queued = old_store.create(
        kind="sweep",
        name="zombie-queued",
        config=sweep_config(),
        base_url="http://stub",
        rounds_total=1,
    )

    app = create_app(
        results_dir=results_dir,
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler()),
        ),
    )

    assert app.state.store.active() is None

    for rid in (stale_running, stale_queued):
        row = app.state.store.get(rid)
        assert row["status"] == "failed"
        assert "服务重启中断" in (row["error"] or "")
        assert row["ended_at"] is not None

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        assert created.status_code == 201

        return await wait_for(app, created.json()["id"], {"completed"})

    done = asyncio.run(run())

    assert done["status"] == "completed"

    assert app.state.tasks == {}


def test_task_cancellation_writes_terminal_state(tmp_path, monkeypatch):
    """Cancelling the background Task writes cancelled status and clears refs."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler(delay=0.2)),
        ),
    )

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(repeats=3),
                "base_url": "http://stub",
            },
        )

        run_id = created.json()["id"]

        assert run_id in app.state.tasks

        task = app.state.tasks[run_id]

        await asyncio.sleep(0.05)

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        return (await call(app, "GET", f"/runs/{run_id}")).json()

    final = asyncio.run(run())

    assert final["status"] == "cancelled"

    assert final["ended_at"] is not None

    assert app.state.tasks == {}

    assert app.state.jobs == {}


def test_failed_sweep_preserves_completed_rounds_on_disk(tmp_path, monkeypatch):
    """When round 2 fails warmup, round 1 remains on disk and in the run."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    gen_calls = {"n": 0}

    def handler(request):

        path = request.url.path

        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        gen_calls["n"] += 1

        # Round 0: 1 warmup + 1 formal = 2 calls succeed.
        # Round 1: 3rd call (warmup) fails with 500.
        if gen_calls["n"] >= 3:
            return httpx.Response(500)

        return httpx.Response(200, stream=Stream(0.0))

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
        ),
    )

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(repeats=3, warmup_per_round=1),
                "base_url": "http://stub",
            },
        )

        run_id = created.json()["id"]

        done = await wait_for(app, run_id, {"failed"})

        summary = await call(app, "GET", f"/runs/{run_id}/summary")

        return done, summary

    done, summary = asyncio.run(run())

    assert done["status"] == "failed"

    assert done["rounds_done"] == 1

    assert done["folder"]

    folder = Path(done["folder"])

    rounds = json.loads((folder / "rounds.json").read_text(encoding="utf-8"))

    assert len(rounds["rounds"]) == 1

    assert summary.status_code == 200

    assert summary.json()["rounds"] == 1


def test_campaign_stop_marks_child_planned_total_and_cancelled(tmp_path, monkeypatch):
    """Stopping a campaign mid-way sets child rounds_total=planned and status=cancelled."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler(delay=0.1)),
        ),
    )

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "campaign",
                "config": {
                    "name": "matrix",
                    "model": MODEL,
                    "prompt": "hello",
                    "concurrency": (1,),
                    "repeats": 4,
                    "requests_per_round": 1,
                    "warmup_per_round": 0,
                    "gpu_interval_s": 60.0,
                    "targets": [
                        {"deployment": "host", "base_url": "http://a"},
                        {"deployment": "docker", "base_url": "http://b"},
                    ],
                },
            },
        )

        run_id = created.json()["id"]

        await asyncio.sleep(0.15)

        await call(app, "POST", f"/runs/{run_id}/stop")

        done = await wait_for(app, run_id, {"cancelled"})

        listing = await call(app, "GET", "/runs")

        return done, listing.json()

    done, runs = asyncio.run(run())

    assert done["status"] == "cancelled"

    children = [r for r in runs if r["kind"] == "sweep"]

    assert len(children) == 1

    child = children[0]

    assert child["rounds_total"] == 4

    assert 0 < child["rounds_done"] < 4

    assert child["status"] == "cancelled"


def test_campaign_failure_registers_finished_targets_and_parent(tmp_path, monkeypatch):
    """If target 2 fails, target 1 is still indexed and parent folder is saved."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    def handler(request):

        path = request.url.path

        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        if str(request.url).startswith("http://b"):
            return httpx.Response(500)

        return httpx.Response(200, stream=Stream(0.0))

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
        ),
    )

    async def run():

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "campaign",
                "config": {
                    "name": "matrix",
                    "model": MODEL,
                    "prompt": "hello",
                    "concurrency": (1,),
                    "repeats": 1,
                    "requests_per_round": 1,
                    "warmup_per_round": 1,
                    "gpu_interval_s": 60.0,
                    "targets": [
                        {"deployment": "host", "base_url": "http://a"},
                        {"deployment": "broken", "base_url": "http://b"},
                    ],
                },
            },
        )

        run_id = created.json()["id"]

        done = await wait_for(app, run_id, {"failed"})

        listing = await call(app, "GET", "/runs")

        return done, listing.json()

    done, runs = asyncio.run(run())

    assert done["status"] == "failed"

    assert "Warmup failed" in (done["error"] or "")

    assert done["folder"]

    assert Path(done["folder"]).is_dir()

    children = [r for r in runs if r["kind"] == "sweep"]

    assert len(children) == 1

    assert children[0]["status"] == "completed"

    assert Path(children[0]["folder"]).parent == Path(done["folder"])


def test_list_runs_clamps_limit_and_enables_wal(tmp_path, monkeypatch):
    """GET /runs?limit= clamps to 1..500 and RunStore uses WAL mode."""

    monkeypatch.setattr(
        "llm_bench.matrix.capture_environment",
        lambda service=None: None,
    )

    db_path = tmp_path / "runs.db"

    app = create_app(
        results_dir=tmp_path / "results",
        db_path=db_path,
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler()),
        ),
    )

    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()

    assert mode.lower() == "wal"

    # Insert two completed runs directly so we can test limit clamping
    for idx in range(2):
        rid = app.state.store.create(
            kind="sweep",
            name=f"run-{idx}",
            config=sweep_config(),
            base_url="http://stub",
            rounds_total=1,
        )
        app.state.store.update(rid, status="completed")

    seen_limits = []
    original_recent = app.state.store.recent

    def spy_recent(limit=50):
        seen_limits.append(limit)
        return original_recent(limit)

    monkeypatch.setattr(app.state.store, "recent", spy_recent)

    async def run():

        low_zero = await call(app, "GET", "/runs?limit=0")

        low_neg = await call(app, "GET", "/runs?limit=-10")

        high = await call(app, "GET", "/runs?limit=9999")

        return low_zero.json(), low_neg.json(), high.json()

    r0, rneg, rhigh = asyncio.run(run())

    assert len(r0) == 1

    assert len(rneg) == 1

    assert len(rhigh) == 2

    assert seen_limits == [1, 1, 500]


def test_capture_environment_runs_off_event_loop(tmp_path, monkeypatch):
    """capture_environment runs in a worker thread so the event loop stays responsive."""

    threads = []

    def slow_capture(service=None):
        threads.append(threading.current_thread())
        time.sleep(0.15)
        return None

    monkeypatch.setattr("llm_bench.matrix.capture_environment", slow_capture)

    app = create_app(
        results_dir=tmp_path / "results",
        client_factory=lambda base_url: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(make_handler()),
        ),
    )

    async def run():

        main_thread = threading.current_thread()

        created = await call(
            app,
            "POST",
            "/runs",
            json={
                "kind": "sweep",
                "config": sweep_config(),
                "base_url": "http://stub",
            },
        )

        # Event loop can still answer /runs immediately while capture_environment sleeps
        t0 = time.monotonic()
        listing = await call(app, "GET", "/runs")
        elapsed = time.monotonic() - t0

        await wait_for(app, created.json()["id"], {"completed"})

        return main_thread, listing.status_code, elapsed

    main_thread, status_code, elapsed = asyncio.run(run())

    assert status_code == 200

    assert elapsed < 0.12

    assert threads

    assert all(thread is not main_thread for thread in threads)
