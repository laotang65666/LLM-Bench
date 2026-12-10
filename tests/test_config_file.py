import re
import shutil
import subprocess
import sys
from pathlib import Path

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


@pytest.mark.parametrize("loader", [load_matrix_config, load_startup_config])
def test_top_level_base_url_wins(tmp_path, loader):
    text = """
model: demo
prompt: hi
base_url: http://top.invalid
service:
  base_url: http://nested.invalid
"""
    if loader is load_matrix_config:
        text += "name: sweep\nconcurrency: [1]\n"
    _, base_url = loader(write(tmp_path, text))
    assert base_url == "http://top.invalid"


@pytest.mark.parametrize("loader", [load_matrix_config, load_startup_config])
@pytest.mark.parametrize("block", ["service", "run", "workload", "monitor", "startup"])
@pytest.mark.parametrize("value", ["not-a-mapping", "null"])
def test_non_mapping_block_is_rejected(tmp_path, loader, block, value):
    text = FLAT if loader is load_matrix_config else "model: demo\nprompt: hi\n"
    with pytest.raises(ConfigError, match=rf"\b{block}\b"):
        loader(write(tmp_path, text + f"\n{block}: {value}\n"))


def test_startup_top_level_max_tokens_wins(tmp_path):
    path = write(tmp_path, "model: demo\nprompt: hi\nmax_tokens: 30\nstartup:\n  max_tokens: 120\n")
    config, _ = load_startup_config(path)
    assert config.max_tokens == 30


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


@pytest.fixture
def run_page():
    """Execute the page's module with in-memory DOM and HTTP substitutes."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to run the offline page checks")
    page = Path(__file__).resolve().parents[1] / "src/llm_bench/static/index.html"
    module = re.search(r'<script type="module">(.*?)</script>', page.read_text(encoding="utf-8"), re.S)[1]
    script = re.sub(r"^import .+;$", "", module, flags=re.M)
    environment = """
const assert = require("node:assert/strict");
const elements = new Map();
const makeElement = () => ({
  value: "", innerHTML: "", textContent: "", parentElement: {},
  addEventListener() {}, setAttribute() {}, appendChild() {},
  querySelector: () => makeElement(),
});
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  },
  createElement: makeElement,
  querySelectorAll: () => [],
};
const window = {addEventListener() {}};
const location = {search: ""};
const setInterval = () => {};
const watchdog = setTimeout(() => { throw new Error("page check did not finish"); }, 3000);
const wireTheme = () => {};
const wireReadouts = () => {};
class MutationObserver { observe() {} }
let fetch = () => new Promise(() => {});
const reply = (data, ok = true) => ({ok, text: async () => JSON.stringify(data)});
const runInfo = (id, status) => ({id, name: id, status, kind: "startup"});
"""

    def run(assertions):
        process = subprocess.run(
            [node, "-"],
            input=environment + script + "\n(async () => {\n" + assertions
            + "\n})().catch((error) => { console.error(error); process.exitCode = 1; })"
            + ".finally(() => clearTimeout(watchdog));",
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        assert process.returncode == 0, process.stderr

    return run


def test_campaign_form_sends_deployment_only_on_targets(run_page):
    run_page("""
  $("kind").value = "campaign";
  $("deployment").value = "top-level";
  $("concurrency").value = "1,2";
  $("requests").value = "2";
  document.querySelectorAll = () => [{
    querySelector: (selector) => ({
      value: selector.includes("deployment") ? "target" : "http://target.invalid",
    }),
  }];
  const config = buildConfig();
  assert.equal(Object.hasOwn(config, "deployment"), false);
  assert.deepEqual(config.targets, [{deployment: "target", base_url: "http://target.invalid"}]);
  for (const kind of ["startup", "sweep"]) {
    $("kind").value = kind;
    assert.equal(buildConfig().deployment, "top-level");
  }
""")


def test_page_escapes_errors_and_startup_notes(run_page):
    run_page("""
  const markup = "<b>untrusted</b>";
  const escaped = "&lt;b&gt;untrusted&lt;/b&gt;";
  picked.add("first").add("second");
  selected = "first";
  fetch = async (path) => path === "/runs/first"
    ? reply(runInfo("first", "completed"))
    : reply({detail: markup}, false);
  await runCompare();
  await refreshDetail();
  for (const content of [
    $("compare-body").innerHTML,
    $("groups").innerHTML,
    startupLedger({notes: [markup]}),
  ]) {
    assert.ok(content.includes(escaped), content);
    assert.ok(!content.includes(markup), content);
  }
""")


@pytest.mark.parametrize("pending_part", ["metadata", "summary", "summary-error"])
def test_polling_discards_stale_detail_and_stops_the_active_run(run_page, pending_part):
    run_page("const pendingPart = " + repr(pending_part) + ";\n" + """
  const old = runInfo("old", "completed");
  const next = runInfo("next", "completed");
  const active = runInfo("active", "queued");
  const stopRequests = [];
  let unblock;
  let notify;
  const started = new Promise((resolve) => { notify = resolve; });
  const wait = () => new Promise((resolve) => { unblock = resolve; notify(); });
  fetch = async (path, options) => {
    if (options?.method === "POST") {
      stopRequests.push(path);
      return reply({});
    }
    switch (path) {
      case "/runs": return reply([active, next, old]);
      case "/runs/old": return pendingPart === "metadata" ? wait() : reply(old);
      case "/runs/old/summary": return pendingPart === "metadata" ? reply({}) : wait();
      case "/runs/next": return reply(next);
      case "/runs/next/summary": return reply({notes: ["next summary"]});
      case "/runs/active": return reply(active);
      default: throw new Error(path);
    }
  };
  selectRun(old.id);
  const oldPoll = refreshDetail();
  await Promise.race([started, oldPoll.then(() => { throw new Error("expected pending request"); })]);
  selectRun(next.id);
  await refreshDetail();
  unblock(pendingPart === "metadata" ? reply(old)
    : pendingPart === "summary-error" ? reply({detail: "stale error"}, false)
    : reply({notes: ["stale summary"]}));
  await oldPoll;
  assert.ok($("detail-title").textContent.includes("next"));
  assert.ok($("groups").innerHTML.includes("next summary"));

  await refreshRuns();
  assert.equal($("stop").disabled, false);
  await stop();
  assert.deepEqual(stopRequests, ["/runs/active/stop"]);

  $("chart-throughput").parentElement.hidden = false;
  $("chart-latency").parentElement.hidden = false;
  selectRun(active.id);
  assert.equal($("groups").innerHTML, "");
  assert.equal($("chart-throughput").parentElement.hidden, true);
  assert.equal($("chart-latency").parentElement.hidden, true);
  await refreshDetail();
  assert.equal($("groups").innerHTML, "");
""")


def test_reselecting_same_run_does_not_restore_its_old_summary(run_page):
    run_page("""
  let finishOld;
  let summaryRequests = 0;
  let onSummary;
  const started = new Promise((resolve) => { onSummary = resolve; });
  fetch = async (path) => {
    if (path === "/runs/other") return reply(runInfo("other", "running"));
    if (path === "/runs/first") return reply(runInfo("first", "completed"));
    assert.equal(path, "/runs/first/summary");
    if (++summaryRequests > 1) return reply({notes: ["new summary"]});
    return new Promise((resolve) => { finishOld = resolve; onSummary(); });
  };
  selectRun("first");
  const old = refreshDetail();
  await started;
  selectRun("other");
  await refreshDetail();
  selectRun("first");
  await refreshDetail();
  finishOld(reply({notes: ["old summary"]}));
  await old;
  assert.ok($("groups").innerHTML.includes("new summary"));
""")
