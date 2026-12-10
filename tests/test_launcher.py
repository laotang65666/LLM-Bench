import socket

import pytest

from llm_bench.launcher import (
    LauncherConfig,
    launch,
    port_open,
    served_models,
    wait_for_port,
)


def free_port() -> int:
    """A port nothing is listening on right now."""

    with socket.socket() as probe:

        probe.bind(("127.0.0.1", 0))

        return probe.getsockname()[1]


def test_closed_port_is_not_open():

    assert port_open("127.0.0.1", free_port(), timeout=0.2) is False


def test_listening_port_is_open():

    with socket.socket() as listener:

        listener.bind(("127.0.0.1", 0))

        listener.listen(1)

        port = listener.getsockname()[1]

        assert port_open("127.0.0.1", port) is True


def test_wait_for_port_gives_up():

    assert wait_for_port("127.0.0.1", free_port(), timeout=0.5) is False


def test_served_models_returns_none_when_absent():

    assert served_models("127.0.0.1", free_port(), timeout=0.3) is None


def make_config(**overrides):

    data = {
        "port": free_port(),
        "ollama_port": free_port(),
        "start_ollama": False,
        "open_browser": True,
    }

    data.update(overrides)

    return LauncherConfig(**data)


def test_launch_opens_the_browser_and_serves(monkeypatch, capsys):

    config = make_config()

    opened = []

    served = []

    code = launch(
        config,
        serve=lambda: served.append(True),
        open_url=opened.append,
    )

    assert code == 0

    assert served == [True]

    assert opened == [f"http://{config.host}:{config.port}/"]

    output = capsys.readouterr().out

    assert "LLM-Bench" in output

    # The parallel setting is the one thing a reader must not forget
    assert "OLLAMA_NUM_PARALLEL" in output


def test_launch_without_starting_ollama(capsys):

    config = make_config()

    assert launch(config, serve=lambda: None, open_url=lambda url: None) == 0

    output = capsys.readouterr().out

    assert "OLLAMA_NUM_PARALLEL" in output


def test_launch_reports_a_missing_ollama(monkeypatch, capsys):

    monkeypatch.setattr(
        "llm_bench.launcher.shutil.which",
        lambda name: None,
    )

    config = make_config(start_ollama=True, ollama_port=free_port())

    code = launch(config, serve=lambda: None, open_url=lambda url: None)

    assert code == 2

    assert "没有找到 ollama" in capsys.readouterr().out


def test_announce_warns_about_a_missing_model(capsys):

    from llm_bench.launcher import announce

    config = make_config(model="qwen2.5:7b-instruct-q4_K_M")

    announce(config, ["bge-m3:latest"])

    output = capsys.readouterr().out

    assert "没有" in output

    # Both ways out must be spelled out
    assert "--models-dir" in output

    assert "--ollama-port" in output


def test_announce_warns_about_an_empty_service(capsys):

    from llm_bench.launcher import announce

    announce(make_config(), [])

    assert "一个模型都没有" in capsys.readouterr().out

def test_launch_refuses_a_busy_port(capsys):

    with socket.socket() as listener:

        listener.bind(("127.0.0.1", 0))

        listener.listen(1)

        port = listener.getsockname()[1]

        code = launch(
            make_config(port=port),
            serve=lambda: (_ for _ in ()).throw(AssertionError("must not serve")),
            open_url=lambda url: None,
        )

    assert code == 2

    assert "已经有服务在跑" in capsys.readouterr().out


def test_models_dir_comes_from_the_environment(monkeypatch, tmp_path):

    from llm_bench.launcher import models_dir_from_env

    monkeypatch.delenv("LLM_BENCH_MODELS", raising=False)

    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))

    assert models_dir_from_env() == tmp_path

    # A path that does not exist is not a usable default
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "missing"))

    assert models_dir_from_env() is None
