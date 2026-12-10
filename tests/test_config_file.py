import subprocess
import sys

import pytest

from llm_bench.config_file import (
    ConfigError,
    load_matrix_config,
    load_startup_config,
)


NESTED = """
name: demo
deployment: docker-host
server_parallel: 2

service:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen2.5:7b

workload:
  prompts:
    - 介绍一下操作系统。
  max_output_tokens: [256]
  temperature: 0

run:
  concurrency: [1, 2]
  repeats: 3
  requests_per_round: 6
  warmup_per_round: 1
  timeout_s: 120

monitor:
  interval_ms: 500

slo:
  ttft_ms: 1000
  tpot_ms: 50
"""

FLAT = """
name: flat
model: qwen2.5:7b
prompt: 你好
concurrency: [1]
requests_per_round: 3
"""


def write(tmp_path, text, name="sweep.yaml"):

    path = tmp_path / name

    path.write_text(text, encoding="utf-8")

    return path


def test_nested_document_shape(tmp_path):

    config, base_url = load_matrix_config(write(tmp_path, NESTED))

    assert config.name == "demo"

    assert config.deployment == "docker-host"

    assert config.server_parallel == 2

    assert config.provider == "ollama"

    assert config.model == "qwen2.5:7b"

    assert config.prompt == "介绍一下操作系统。"

    assert config.max_tokens == 256

    assert config.temperature == 0.0

    assert config.concurrency == (1, 2)

    assert config.repeats == 3

    assert config.requests_per_round == 6

    assert config.warmup_per_round == 1

    assert config.timeout_s == 120.0

    # monitor.interval_ms is the same quantity as gpu_interval_s
    assert config.gpu_interval_s == 0.5

    assert config.slo is not None

    assert config.slo.ttft_ms == 1000.0

    assert config.slo.tpot_ms == 50.0

    assert base_url == "http://127.0.0.1:11434"


def test_flat_document_shape(tmp_path):

    config, base_url = load_matrix_config(write(tmp_path, FLAT))

    assert config.name == "flat"

    assert config.concurrency == (1,)

    assert config.requests_per_round == 3

    assert base_url is None

    # Defaults still apply
    assert config.provider == "ollama"

    assert config.warmup_per_round == 1


def test_top_level_wins_over_nested(tmp_path):

    text = NESTED.replace(
        "name: demo",
        "name: demo\nmodel: override-model",
    )

    config, _ = load_matrix_config(write(tmp_path, text))

    assert config.model == "override-model"


def test_unknown_key_is_rejected(tmp_path):

    text = FLAT + "\nnonsense: 1\n"

    with pytest.raises(ConfigError, match="unknown keys: nonsense"):

        load_matrix_config(write(tmp_path, text))


def test_missing_required_field(tmp_path):

    text = "name: demo\nprompt: 你好\n"

    with pytest.raises(ConfigError, match="missing required field"):

        load_matrix_config(write(tmp_path, text))


def test_broken_yaml(tmp_path):

    with pytest.raises(ConfigError, match="not valid YAML"):

        load_matrix_config(write(tmp_path, "name: [unclosed\n"))


def test_empty_document(tmp_path):

    with pytest.raises(ConfigError, match="top level"):

        load_matrix_config(write(tmp_path, "- just\n- a list\n"))


def test_invalid_value_is_explained(tmp_path):

    text = FLAT.replace("concurrency: [1]", "concurrency: [0]")

    with pytest.raises(ConfigError, match="concurrency"):

        load_matrix_config(write(tmp_path, text))


def test_slo_needs_both_objectives(tmp_path):

    text = FLAT + "\nslo:\n  ttft_ms: 1000\n"

    with pytest.raises(ConfigError, match="slo is missing"):

        load_matrix_config(write(tmp_path, text))


def test_startup_document(tmp_path):

    text = """
service:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen2.5:7b
workload:
  prompt: 你好
startup:
  unload_first: true
  ready_timeout_s: 120
"""

    config, base_url = load_startup_config(write(tmp_path, text))

    assert config.model == "qwen2.5:7b"

    assert config.unload_first is True

    assert config.ready_timeout_s == 120.0

    assert base_url == "http://127.0.0.1:11434"


def test_cli_preview_reads_the_file(tmp_path):

    path = write(tmp_path, NESTED)

    process = subprocess.run(
        [sys.executable, "-m", "llm_bench", "preview", "--config", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert process.returncode == 0, process.stderr

    assert "rounds: 6" in process.stdout

    # 6 rounds of 6 formal plus 1 warmup request
    assert "total requests: 42" in process.stdout


def test_cli_reports_a_broken_file(tmp_path):

    path = write(tmp_path, "name: demo\n")

    process = subprocess.run(
        [sys.executable, "-m", "llm_bench", "preview", "--config", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert process.returncode != 0

    assert "invalid configuration" in (process.stderr + process.stdout)
