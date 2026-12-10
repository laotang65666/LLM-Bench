"""Start everything a session needs, in one command.

Two processes have to be up before a sweep can run: the inference service and
this tool's own interface. Typing that into two terminals every time is the
main friction before an experiment, so this module starts both, opens the
browser, and shuts down only what it started.
"""

import os
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from .client import model_matches


@dataclass(frozen=True, kw_only=True)
class LauncherConfig:
    """What to start and where."""

    host: str = "127.0.0.1"
    port: int = 8123

    ollama_host: str = "127.0.0.1"
    ollama_port: int = 11434
    models_dir: Path | None = None
    parallel: int | None = None
    start_ollama: bool = True

    model: str = "qwen2.5:7b-instruct-q4_K_M"

    open_browser: bool = True
    results_dir: Path = Path("results")


def port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """True when something already accepts connections there."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:

        probe.settimeout(timeout)

        return probe.connect_ex((host, port)) == 0


def wait_for_port(host: str, port: int, timeout: float = 60.0) -> bool:
    """Poll until the port answers or the timeout passes."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if port_open(host, port):

            return True

        time.sleep(0.3)

    return False


def served_models(host: str, port: int, timeout: float = 3.0) -> list[str] | None:
    """Models the service reports, or None when it does not answer."""

    try:

        response = httpx.get(
            f"http://{host}:{port}/api/tags",
            timeout=timeout,
            trust_env=False,
        )

        payload = response.json()

    except (httpx.HTTPError, ValueError):

        return None

    entries = payload.get("models") if isinstance(payload, dict) else None

    if not isinstance(entries, list):

        return None

    return [
        entry["name"]
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    ]


def _ollama_env(config: LauncherConfig) -> dict:
    """Environment for a service we start ourselves."""

    env = dict(os.environ)

    if config.models_dir is not None:

        env["OLLAMA_MODELS"] = str(config.models_dir)

    env["OLLAMA_HOST"] = f"{config.ollama_host}:{config.ollama_port}"

    if config.parallel is not None:

        env["OLLAMA_NUM_PARALLEL"] = str(config.parallel)

    return env


def start_ollama(config: LauncherConfig, log_path: Path) -> subprocess.Popen | None:
    """Start the inference service, or return None when it is unavailable."""

    executable = shutil.which("ollama")

    if executable is None:

        return None

    log_path.parent.mkdir(parents=True, exist_ok=True)

    handle = log_path.open("a", encoding="utf-8")

    process = subprocess.Popen(
        [executable, "serve"],
        env=_ollama_env(config),
        stdout=handle,
        stderr=subprocess.STDOUT,
        cwd=log_path.parent,
    )

    handle.close()

    return process


def _open_later(url: str, delay: float = 1.5) -> None:
    """Open the browser once the server has had a moment to bind."""

    timer = threading.Timer(delay, lambda: webbrowser.open(url))

    timer.daemon = True

    timer.start()


def models_dir_from_env() -> Path | None:
    """Where the weights are, when the shell already says so."""

    for name in ("LLM_BENCH_MODELS", "OLLAMA_MODELS"):

        value = os.environ.get(name)

        if value and Path(value).is_dir():

            return Path(value)

    return None


def announce(config: LauncherConfig, models: list[str] | None) -> None:
    """Print the few things the user has to know before filling the form."""

    url = f"http://{config.host}:{config.port}/"

    print("=" * 60)
    print("  LLM-Bench 已就绪")
    print("=" * 60)
    print(f"  界面        {url}")
    print(f"  接口文档    {url}docs")
    print(f"  推理服务    http://{config.ollama_host}:{config.ollama_port}")
    print(f"  结果目录    {config.results_dir.resolve()}")
    print()

    if models:

        print(f"  服务里有    {', '.join(models)}")

        if not model_matches(config.model, models):

            print(
                f"  ⚠ 这个服务里没有 {config.model}。两种处理："
            )

            print(
                "    · 想用本命令启动的实例：先停掉现有服务，再加 "
                "--models-dir 指向权重目录重跑"
            )

            print(
                "    · 想留着现有服务：换一个端口，例如 "
                f"--ollama-port {config.ollama_port + 1}"
            )

    elif models == []:

        print("  ⚠ 服务里一个模型都没有")

    print()
    print("  表单里记得填「服务端并行度」：启动 Ollama 时的 OLLAMA_NUM_PARALLEL，")
    print("  1 表示排队，2 以上才是真并行，两种情况的结论完全相反。")
    print()
    print("  按 Ctrl+C 结束（只会关掉这次启动的进程）")
    print("=" * 60)


def launch(
    config: LauncherConfig,
    *,
    serve,
    open_url=_open_later,
) -> int:
    """
    Start the service if needed, then run the interface until interrupted.

    Args:
        config: Where to listen and what to start.
        serve: Callable that blocks while serving the interface.
        open_url: Called with the interface URL; injectable for tests.

    Returns:
        Process exit code.
    """

    child: subprocess.Popen | None = None

    # Binding twice is the classic second-launch failure; say it plainly
    # instead of letting uvicorn fail with a raw errno.
    if port_open(config.host, config.port):

        print(
            f"{config.host}:{config.port} 已经有服务在跑。"
            "关掉那个窗口，或用 --port 换一个端口。"
        )

        return 2

    # An environment variable is a reasonable default for the weights
    if config.models_dir is None:

        config = replace(config, models_dir=models_dir_from_env())

    if config.start_ollama and not port_open(config.ollama_host, config.ollama_port):

        log_path = Path("logs") / "ollama.log"

        child = start_ollama(config, log_path)

        if child is None:

            print(
                "没有找到 ollama 命令。先安装 Ollama，或用 --no-ollama "
                "连接已经在跑的服务。"
            )

            return 2

        if not wait_for_port(config.ollama_host, config.ollama_port, timeout=90):

            print(f"Ollama 没能启动，日志在 {log_path.resolve()}")

            child.terminate()

            return 2

        print(f"已启动 Ollama（PID {child.pid}），日志 {log_path}")

    elif config.start_ollama:

        print(
            f"{config.ollama_host}:{config.ollama_port} 已有服务，直接复用"
        )

    models = served_models(config.ollama_host, config.ollama_port)

    announce(config, models)

    if config.open_browser:

        open_url(f"http://{config.host}:{config.port}/")

    try:

        serve()

    except KeyboardInterrupt:

        pass

    finally:

        if child is not None:

            child.terminate()

            try:

                child.wait(timeout=15)

            except subprocess.TimeoutExpired:

                child.kill()

            print("已关闭这次启动的 Ollama")

    return 0
