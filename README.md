# LLM-Bench

LLM-Bench 用于测试已部署的 Ollama 推理服务。它并发发送流式请求，记录首段文本延迟、生成速度和成功率，并在实验期间采集本机 NVIDIA GPU 的资源数据。使用者负责部署模型和启动服务。

**版本 0.2.0** · Python 3.12 及以上 · 以下命令在仓库根目录的 Windows PowerShell 中运行。

## 先选一个入口

| 目标 | 命令 | 运行条件 |
| --- | --- | --- |
| 离线验证并发和计时 | `python ./examples/batch_demo.py` | 仅需项目环境 |
| 检查一次流式请求 | `python ./examples/one_request.py` | Ollama 和模型 |
| 比较并发度 2 和 1 | `python ./examples/local_benchmark.py` | Ollama 和模型 |
| 模拟任务并在结束后打印 GPU 样本 | `python ./examples/monitor_demo.py` | 本机可运行 `nvidia-smi` |
| 采集约 10 秒并保存 CSV | `python ./examples/record_gpu.py` | 本机可运行 `nvidia-smi` |
| 完成预热、正式测试、监控和保存 | `python ./examples/run_experiment.py` | Ollama、模型和本机 `nvidia-smi` |

首次使用建议先跑离线示例。它用模拟响应分别执行两组请求，每组应显示 `Success: 6/6`。模拟耗时只用于验证程序流程。

本地并发对比默认先跑并发 2，再跑并发 1，每个并发度预热 1 次并正式测量 6 次。下面的命令改为先跑并发 1，每个并发度正式测量 12 次。

```powershell
./.venv/Scripts/python.exe ./examples/local_benchmark.py --order 1,2 --requests 12
```

加上 `--both-orders` 可以连续跑完两种顺序。下面的命令先跑并发 1 → 2，再跑并发 2 → 1。每轮各保存到一个独立的 `results/local_*` 目录。

```powershell
./.venv/Scripts/python.exe ./examples/local_benchmark.py --order 1,2 --requests 3 --both-orders
```

两轮合计发送 16 次请求，其中 4 次预热、12 次正式测量。每组正式统计只包含该组的 3 次正式请求。

对比脚本可以接收一个或多个结果目录，并按命令中的顺序逐轮读取 `c1_formal.json` 和 `c2_formal.json`。运行下方示例前，将路径替换为实验终端中每条 `Results:` 后显示的目录。

```powershell
./.venv/Scripts/python.exe ./examples/compare_results.py ./results/local_FIRST_ROUND ./results/local_SECOND_ROUND
```

输出表显示两种并发度下的输出吞吐量、平均 TTFT 和平均请求耗时。变化率以同轮并发 1 的数值为基准，缺失值和无法计算的变化率显示为 `N/A`。

## 准备环境

### 首次安装

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
python ./examples/batch_demo.py
```

可编辑安装会直接使用 `src/llm_bench` 下的代码。`[test]` 会同时安装 pytest。自动化测试无需启动 Ollama，也无需 GPU。

想让 `environment.json` 记录主机 CPU 与内存，再装上 `monitor` 可选依赖：

```powershell
python -m pip install -e ".[test,monitor]"
```

不装也能跑，快照里会写明 `psutil is not installed; host load is unavailable`，不会用 0 冒充缺失。

### 关机后回到工作区

已有可用的 `.venv` 时直接复用。按实际位置修改项目路径，在 PowerShell 中运行以下命令。

```powershell
Set-Location <克隆下来的仓库根目录> -ErrorAction Stop
code .
```

在 VS Code 中选择“终端 → 新建终端”，在新的 PowerShell 里运行以下命令。

```powershell
./.venv/Scripts/Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pytest -q
```

解释器应位于当前项目的 `.venv/Scripts/` 下。也可以跳过激活，直接用 `./.venv/Scripts/python.exe -m pytest -q` 运行测试。

## 跑一次完整实验

1. 确认 Ollama 服务已在 `http://127.0.0.1:11434` 运行。如果尚未启动，可在单独的终端运行 `ollama serve` 并保持该终端打开。
2. 用 `ollama list` 确认已部署的模型名称，用 `nvidia-smi` 确认本机能读取 GPU 数据。
3. 打开 [完整实验示例](examples/run_experiment.py)，核对 `ExperimentConfig` 和 HTTP 客户端的 `base_url`。使用其他模型时，将 `model` 改成列表里的完整名称。
4. 在项目终端执行以下命令，记录终端末尾打印的结果目录。

```powershell
python ./examples/run_experiment.py
$LASTEXITCODE
```

| 示例参数 | 当前值 | 含义 |
| --- | --- | --- |
| `model` | `qwen2.5:7b-instruct-q4_K_M` | Ollama 模型名称 |
| `prompt` | 请用300字左右介绍计算机操作系统的主要功能。 | 预热与正式请求共用同一提示词 |
| `warmup_requests` | 1 | 串行预热次数，设为 0 可跳过 |
| `num_requests` | 6 | 正式请求总数 |
| `concurrency` | 1 | 客户端同时执行的正式请求数上限 |
| `max_tokens` | 256 | 每次请求的输出上限 |
| `temperature` | 0 | 采样温度 |
| `timeout_s` | 180 | 单次推理请求的超时秒数 |
| `gpu_interval_s` | 1.0 | GPU 采样的目标间隔，单位为秒 |

完整示例先启动 GPU 监控，再执行预热和正式测试。预热失败会中止实验，本次不会生成完整报告。正式请求出现可记录的失败时，示例先保存结果，再以退出码 1 结束。全部成功且保存完成时退出码为 0。

### 换成 vLLM 或其他 OpenAI 兼容服务

同一入口可以切换协议。`openai` 走 `/v1/chat/completions` 流式接口，适用于 vLLM 以及 Ollama 提供的兼容层。

```powershell
./.venv/Scripts/python.exe ./examples/run_experiment.py --provider openai --base-url http://127.0.0.1:8000 --deployment docker-bridge
```

`--base-url` 带不带 `/v1` 都可以：以 `/v1` 结尾时只追加 `/chat/completions`，否则补全 `/v1/chat/completions`。`--deployment` 是写入 `config.json` 和 `summary.json` 的部署标签，做宿主机与容器对比时用它区分，建议统一使用 `host`、`docker-host`、`docker-bridge`。

| 命令行参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--provider` | `ollama` | `ollama` 原生 generate 接口，或 `openai` 兼容 chat completions 接口 |
| `--base-url` | 按协议取本地端口 | Ollama 为 `http://127.0.0.1:11434`，OpenAI 兼容为 `http://127.0.0.1:8000` |
| `--deployment` | `local` | 部署标签，对照实验必须显式填写 |
| `--model` | `qwen2.5:7b-instruct-q4_K_M` | 服务端模型名称 |
| `--requests` | 6 | 正式请求数 |
| `--concurrency` | 1 | 客户端并发上限 |
| `--warmup` | 1 | 串行预热次数，设为 0 跳过 |
| `--max-tokens` | 256 | 输出上限 |

两条协议记录同一套客户端指标，差别在服务端字段：Ollama 会返回加载、输入处理和输出生成耗时，OpenAI 兼容接口通常不提供，对应字段留 `null`。token 计数取自服务端 `usage`，缓存命中取 `prompt_tokens_details.cached_tokens`，缺失留空、真实的 0 保留为 0。

## 跑 45 轮矩阵（多部署）

一次扫描只对一个服务，所以"宿主机 vs 两种容器"是三组扫描。矩阵任务把同一套工作负载串到多个目标上跑：

```
3 个部署目标 × 5 档并发 × 3 次重复 = 45 轮
```

界面里把任务类型选成"45 轮矩阵（多部署）"，或在地址后加 `?kind=campaign`；每行填一个目标的部署标签和服务地址，下面会实时算出总轮数。命令行与接口等价：

```json
{
  "kind": "campaign",
  "config": {
    "name": "colossus",
    "model": "qwen2.5:7b-instruct-q4_K_M",
    "prompt": "请用300字左右介绍计算机操作系统的主要功能。",
    "provider": "ollama",
    "server_parallel": 2,
    "concurrency": [1, 2, 4, 8, 16],
    "repeats": 3,
    "requests_per_round": 16,
    "warmup_per_round": 1,
    "slo": { "ttft_ms": 1000, "tpot_ms": 50 },
    "targets": [
      { "deployment": "host", "base_url": "http://127.0.0.1:8000" },
      { "deployment": "docker-host", "base_url": "http://127.0.0.1:8001" },
      { "deployment": "docker-bridge", "base_url": "http://127.0.0.1:8002" }
    ]
  }
}
```

行为约定：

- **每轮请求数必须不小于最高并发档位**（默认 16），否则第一轮就装不下。
- 每个目标跑完立刻落盘到 `results/campaign_*/` 下的一个独立 `sweep_*` 目录，**中途失败或停止不会丢掉已完成的组**。
- 顶层 `campaign.json` 在开跑前就写好，每完成一个目标重写一次，含计划轮数、已完成轮数与各组摘要；`finished: false` 表示被中途停止。
- 每个目标同时登记为一条独立的扫描记录，因此**对照、单目标报告、summary 都能直接用**，不用手工找目录。
- 进度按全部 45 轮计（`rounds_done / rounds_total`），停止在当前轮结束后生效。

耗时参考：本机单轮 16 条请求约 100 秒，45 轮接近 75 分钟。放到 3090 上会短很多，但仍是长任务——建议先跑 2 档 × 1 次重复确认配置无误，再开全量。

## 用 YAML 写一次实验

CLI 参数够用，但一次完整实验会到十来个，写成文件更好核对。`--config` 接受设计稿里那种嵌套写法，也接受扁平写法。

```powershell
python -m pip install -e ".[test,api,yaml]"
./.venv/Scripts/python.exe -m llm_bench preview --config ./examples/sweep.yaml
./.venv/Scripts/python.exe -m llm_bench run --config ./examples/sweep.yaml
```

[examples/sweep.yaml](examples/sweep.yaml) 就是设计稿里的那组参数。可用的块：

| 块 | 字段 |
| --- | --- |
| 顶层 | `name` `deployment` `server_parallel` `model` `prompt` `concurrency` `repeats` `requests_per_round` `warmup_per_round` `max_tokens` `temperature` `timeout_s` `gpu_interval_s` `rotate` |
| `service` | `provider` `model` `base_url` `deployment` `server_parallel` |
| `workload` | `prompt` 或 `prompts`（取第一条）、`max_tokens` 或 `max_output_tokens`、`temperature` |
| `run` | `concurrency` `repeats` `requests_per_round` `warmup_per_round` `timeout_s` `rotate` |
| `monitor` | `interval_ms` 或 `gpu_interval_s` |
| `slo` | `ttft_ms` `tpot_ms` `success_rate` |
| `startup` | 启动测量专用：`unload_first` `ready_timeout_s` `poll_interval_s` |

顶层字段优先于同名嵌套字段；出现未知键会直接报错并列出名字，不会静默忽略。

## 跑并发矩阵

单轮实验用上面的示例；要按并发度扫描并重复多轮，用模块入口。

```powershell
# 先看轮次表，不联网、不写文件
./.venv/Scripts/python.exe -m llm_bench preview --concurrency 1,2,4 --repeats 3 --requests 6

# 真正执行，结果写到 results/sweep_*
./.venv/Scripts/python.exe -m llm_bench run --concurrency 1,2,4 --repeats 3 --requests 6 --deployment host
```

轮数 = 并发档位数 × 重复次数。每个重复内部按并发档位顺序执行，默认每次重复把起点后移一位（`--no-rotate` 关闭），避免机器漂移总是落在同一档位。每轮单独采样 GPU，结束时在 `results/sweep_*` 下写四个文件。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 扫描配置：并发元组、重复次数、请求数、预热次数、provider、deployment |
| `rounds.json` | 按执行顺序的逐轮记录，`warmup` 与 `formal` 两个批次各自保留逐请求指标 |
| `gpu.csv` | 全部采样，`round_index` 标出所属轮次 |
| `summary.json` | 按并发度聚合的结果：每项指标取各轮的中位数、最小值、最大值与有效轮数 |
| `environment.json` | 扫描开始前与结束后的机器与服务快照 |

`environment.json` 记下 GPU 型号、驱动版本、Python 版本、服务暴露的模型、模型是否已驻留，以及主机负载基线。前后两次快照能看出扫描期间是否发生了变化：常见的例子是开始前模型未驻留、结束后已驻留，这说明首轮包含冷启动，比较时不能直接和其它轮混算。装了 `psutil` 才会记录 CPU 与内存，未安装时快照里写明原因而不是填 0。

聚合口径：每轮先算出自己的吞吐与延迟分位数，再跨轮取中位数——不是把所有请求混在一起算尾延迟。成功率按 `成功数 / 总请求数` 汇总，失败请求留在分母里。预热批次的请求不计入任何统计。文本块间隔同理：每轮先取各请求 ITL-P95 的均值，再跨轮取中位数。

| 命令行参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--concurrency` | `1` | 逗号分隔的并发档位，例如 `1,2,4,8,16` |
| `--repeats` | 1 | 每个档位重复几轮 |
| `--requests` | 6 | 每轮正式请求数，不能小于最大并发档位 |
| `--warmup` | 1 | 每轮串行预热次数，设为 0 跳过 |
| `--gpu-interval` | 1.0 | 每轮 GPU 采样间隔，单位秒 |
| `--no-rotate` | 关闭 | 保持每个重复的并发顺序一致 |
| `--results` | `results` | 结果根目录 |
| `--ttft-slo` | 不启用 | goodput 目标：可接受的 TTFT 上限，单位毫秒 |
| `--tpot-slo` | 不启用 | goodput 目标：可接受的 TPOT 上限，单位毫秒/token |
| `--success-slo` | 0.99 | goodput 的整组成功率门槛 |
| `--server-parallel` | 不声明 | 服务端并行度，例如 `OLLAMA_NUM_PARALLEL=2` 就填 2 |

### 必须声明服务端并行度

同一个"客户端并发 2"，在服务端并行度 1 时是纯排队（吞吐不变、TTFT 暴涨），在并行度 2 时是真批处理（吞吐接近翻倍、TTFT 不变）。**不写这个值，并发结论无法解释。**

```powershell
./.venv/Scripts/python.exe -m llm_bench run --concurrency 1,2,4 --server-parallel 2 --deployment host
```

该值由使用者声明，不是测量结果：Ollama 不通过 API 暴露它。它会写进 `config.json` 与 `summary.json`，`compare` 会把它当作可控字段；若某次扫描没有记录，对照表会写 `server parallelism not recorded`，而不是假装一致。

### 有效吞吐量 goodput

同时给 `--ttft-slo` 和 `--tpot-slo`，扫描就会额外统计 goodput：**成功且同时满足两个延迟目标的请求**所贡献的吞吐，其余一律不计。

```powershell
./.venv/Scripts/python.exe -m llm_bench run --concurrency 1,2,4 --repeats 3 --requests 6 --ttft-slo 1000 --tpot-slo 50
```

| 概念 | 口径 |
| --- | --- |
| 原始吞吐 | 所有成功请求的输出 token 数 ÷ 整批墙钟秒数 |
| goodput | 只统计合格请求的输出 token 数 ÷ 同一批墙钟秒数 |
| 合格请求 | `success` 且 `ttft ≤ --ttft-slo` 且 `tpot ≤ --tpot-slo`；缺 TTFT 或 TPOT 的请求不算合格 |
| 成功率门槛 | `--success-slo` 是整组门槛，不是乘数；未达标时 `success_gate_met` 为 `false`，goodput 仍照常给出 |

阈值会写进 `config.json` 与 `summary.json` 的 `slo` 字段，各组另有 `goodput` 对象。**阈值不同结论就不同**，报 goodput 必须连阈值一起给。

本机一次对照（RTX 4060 Laptop，7B-Q4，阈值 TTFT ≤ 1000 ms / TPOT ≤ 50 ms）：

| 场景 | 并发 | 原始吞吐 | goodput | 合格请求 |
| --- | ---: | ---: | ---: | ---: |
| 默认 `NUM_PARALLEL=1` | 1 | 23.96 tok/s | 23.96 tok/s | 100% |
| 默认 `NUM_PARALLEL=1` | 4 | 23.62 tok/s | 3.94 tok/s | 17% |
| `OLLAMA_NUM_PARALLEL=2` | 1 | 32.91 tok/s | 32.91 tok/s | 100% |
| `OLLAMA_NUM_PARALLEL=2` | 2 | 62.32 tok/s | 54.82 tok/s | 83% |

同样是"并发 2"，默认配置下 goodput 掉到 1/6，开并行后反而接近线性增长——吞吐没变好不代表并发没用，而是那台机器的服务端没开并行。

### 把扫描结果画成图

`tools/plot_sweep.py` 读取一个扫描目录，把四张图写到该目录的 `figures/` 下。

```powershell
./.venv/Scripts/python.exe ./tools/plot_sweep.py ./results/sweep_20261210_131546_dio0lgrp
```

| 图 | 内容 |
| --- | --- |
| `01_throughput.png` | 输出吞吐中位数随并发度的变化，误差棒是跨轮的最小到最大 |
| `02_latency_ttft_tpot.png` | TTFT 与 TPOT 的中位数随并发度变化 |
| `03_latency_percentiles.png` | 每轮请求延迟的中位数与 P95（旧结果没有中位数字段时回退到均值，并在图例注明） |
| `04_timeline.png` | 每轮正式请求的时间条，叠加同轮 GPU 利用率 |

绘图只依赖 matplotlib，不依赖 pandas。时间对齐按"同一台机器、去掉时区后的本地时间"处理：`rounds.json` 里带偏移、`gpu.csv` 里不带，两者相减得到相对本轮开始的秒数。若项目 `.venv` 里没有 matplotlib，可另建一个装了它的环境来跑这个脚本，或直接 `pip install matplotlib`。

### 对照多次扫描

```powershell
./.venv/Scripts/python.exe -m llm_bench compare ./results/sweep_A ./results/sweep_B
```

按并发度并排列出每次扫描的吞吐与延迟中位数，最后给出"不可直接比较"的原因：模型、协议、输出上限、温度、每轮请求数、预热次数、提示词、GPU、驱动。某个字段在部分扫描里没有记录时写成 `not recorded`，不会误报成"不同"。若所有结果使用同一个 `deployment` 标签，会明确提示这只是重复性检查，而不是部署之间的差异。宿主机与容器对照时，三组各存一个扫描目录，用这一条命令并排看。

`compare` 只接受 `sweep_*` 目录。单轮实验目录（`experiment_*`）没有按并发度分组，传进去会直接报错，而不是安静地输出一张空表。

## 许可与第三方

代码以 MIT 许可发布，见 [LICENSE](LICENSE)。仓库自带的前端资源（ECharts、Saira 字体、界面组件套件）来源与许可见 [THIRD-PARTY.md](THIRD-PARTY.md)——它们是为了离线运行才随包分发，界面不含任何游戏素材。

## 一条命令启动

Windows 双击仓库根目录的 `start.cmd`，或者：

```powershell
./.venv/Scripts/python.exe -m llm_bench launch
```

它会检查并用（或启动）推理服务，起界面，自动打开浏览器，按 `Ctrl+C` 时只关掉自己起的进程。常用开关：`--models-dir`（权重目录）、`--parallel`（`OLLAMA_NUM_PARALLEL`）、`--port`、`--no-ollama`、`--no-browser`。启动横幅会列出服务里现有的模型，缺模型时直接警告。

## 用 HTTP 接口跑

CLI 能做的事，服务端也能做，两者共用同一套核心。装上接口依赖后启动：

```powershell
python -m pip install -e ".[test,api]"
./.venv/Scripts/python.exe -m llm_bench serve --port 8123
```

| 接口 | 作用 |
| --- | --- |
| `POST /runs` | 提交一次扫描或启动测量，立即返回任务 id 并开始执行 |
| `GET /runs` | 最近的任务列表，新的在前 |
| `GET /runs/{id}` | 单个任务的状态、进度（`rounds_done` / `rounds_total`）与产物目录 |
| `POST /runs/{id}/stop` | 请求停止；当前轮跑完才停，已完成的结果保留 |
| `GET /runs/{id}/summary` | 读回该任务保存的 `summary.json` 或 `startup.json` |
| `GET /runs/{id}/report` | 导出单文件 HTML 报告，可直接下载、邮件转发 |
| `GET /compare?ids=a,b` | 把两个以上扫描并排对照，并列出不可直接比较的原因 |

提交示例：

```powershell
$body = @{
  kind = "sweep"
  base_url = "http://127.0.0.1:11434"
  config = @{
    name = "api-run"; model = "qwen2.5:7b-instruct-q4_K_M"
    prompt = "请用100字介绍操作系统"; provider = "ollama"
    deployment = "host"; server_parallel = 1
    concurrency = @(1, 2, 4); repeats = 3; requests_per_round = 6
  }
} | ConvertTo-Json -Depth 6

Invoke-RestMethod -Method Post http://127.0.0.1:8123/runs -Body $body -ContentType "application/json"
```

几点约定：

- **同一时间只允许一个任务**，第二个请求返回 `409`。压测和别的任务抢同一张卡，数据就没有意义。
- 配置非法返回 `422`，错误信息里带字段名。
- 任务的目录、状态和历史记在 `results/runs.db`（SQLite）；结果文件本身仍是四个 JSON/CSV，可以脱离数据库单独使用。
- 停止只在轮次边界生效：当前这一轮会跑完，已完成轮次写进 `rounds.json`，状态记为 `cancelled`。
- 建任务前会先问一次服务：不可达、或服务里没有该模型，直接 `422` 并列出实际可用的模型，不启动注定失败的任务。请求体传 `"probe": false` 可跳过。
- 报告是**自包含**的：样式内联、图表是 Python 画的内联 SVG，没有脚本、没有外部字体，断网或作为附件转发都能看。
- 对照至少两个任务，`/compare` 会给出各并发档位并排的数值，以及"模型/协议/输出上限/温度/每轮请求数/预热次数/提示词/GPU/驱动/服务端并行度"里哪些不一致、哪些根本没记录。所有标签相同时会明确提示：这次比的是重复性，不是部署差异。

在 PowerShell 里发中文请求有个坑：`Invoke-RestMethod -Body $json` 在 PowerShell 5.1 下按 ISO-8859-1 编码字符串体，中文会变成 `?`。要么写成 UTF-8 文件再 `curl.exe --data-binary`，要么用浏览器界面提交。程序一侧按 UTF-8 解析，不会二次破坏。

### 浏览器界面

启动服务后打开 `http://127.0.0.1:8123/`，不用命令行也能干活：

- 左侧表单：任务类型（扫描 / 启动测量）、协议、服务地址、模型、提示词、部署标签、服务端并行度、并发档位、重复次数、每轮请求与预热，以及 goodput 的两个目标；
- 右侧任务表：状态、进度实时刷新，点一行看详情；
- 详情区：进度条、吞吐与 goodput 曲线、TTFT/TPOT 曲线（对数轴）、逐档位结果表；启动测量则显示冷热状态、就绪、首字与加载耗时；右上"导出报告"下载单文件 HTML。
- 对照：勾选两条以上记录（或直接打开 `/?compare=id1,id2`），下方出现并排表与不可比说明。

页面是单个静态文件，ECharts 已随包附带（`src/llm_bench/static/echarts.min.js`），**不依赖 CDN，离线也能用**。它只调用上面那几个接口，改样式直接改 `index.html`，刷新即见，没有构建步骤。

#### 为什么不用 Vue 3 + Vite

设计稿第 4 节写的是 Vue 3 + Vite + TypeScript，并同时注明"库的选择可随实现调整"。这里选择单页静态实现，理由是有约束的：

| 约束 | 静态单页 | Vue + Vite |
| --- | --- | --- |
| 答辩现场一条命令演示 | `serve` 起服务即可，无构建 | 需提前构建并确认产物与接口配套 |
| Linux 服务器可能无外网 | 资源全部随包 | 需离线准备好 `dist/`，现场改界面无法重编译 |
| 单人维护、时间在实验上 | 648 行一处可读 | 多一层 Node/TS/构建链 |
| 一年后交接 | 懂 DOM 就能改 | 需懂框架与工具链 |

**改用 Vue 的触发条件**（写在这里，免得以后又纠结）：出现多路由页面；前端脚本超过约 1500 行或出现多图联动筛选；转为多人协作并有人维护构建流水线。三者都不满足时，继续往 `static/` 里按职责拆原生 ES module 文件。

这个判断经过两个外部模型独立评审（`gpt-6.2-sol` 与 Antigravity/Gemini），两边结论一致选单页，并且各自指出了页面里的真实缺陷，已逐条修掉。

#### 界面风格

变体卡：**冷库（ice / cool / tight / grid / standard / calm）** —— 数据与监控类工具对应的预设：强调色青、纸色偏青灰、切角收紧、网格底纹、密度标准、动效收敛。页面类型是"控制台"：深色命令栏、大数字看板、下面是干活用的列表和表单。`?theme=dark` 或右上角"深浅"可切换深色。

样式来自本地安装的 `endfield-ui` skill，资产已随包复制到 `src/llm_bench/static/ef/`（`endfield.css`、`fx.js`、`variant.js`、等高线 SVG、Saira 可变字体及其 SIL OFL 许可证）。看板上的数字全部来自接口，没有占位值。

## 测启动

稳态扫描回答"跑起来以后有多快"，启动测量回答"从启动到能接受请求要多久、首个请求等了多久"。

```powershell
# 冷启动：先要求服务卸载模型，再开始测量
./.venv/Scripts/python.exe -m llm_bench startup --unload-first --deployment host

# 热启动：模型已经驻留
./.venv/Scripts/python.exe -m llm_bench startup --deployment host
```

容器场景把 `docker start` 放在这条命令之前紧邻执行，`ready_s` 就是从启动到可接受请求的时间。本机没有 Docker 时，用 `--unload-first` 构造"权重不在显存"的状态，得到的是同一个物理量的近似。

| 输出 | 含义 |
| --- | --- |
| `ready_s` | 从测量开始到服务应答轻量查询的时间，只探测不触发推理 |
| `first_token_ms` | 第一条请求的首段文本延迟，冷启动时包含模型加载 |
| `load_ms` | 服务端报告的加载耗时。Ollama 提供，OpenAI 兼容接口通常不提供 |
| `unload_s` | 发起卸载到权重真正释放的时间，仅在 `--unload-first` 时存在 |
| `cold` | 测量开始时权重是否不在内存。服务不报告驻留信息时为 `null`，不能当成 `false` |

产物写到 `results/startup_*/`：`config.json`、`startup.json`（含首条请求的完整记录）、`environment.json`（前后两次机器快照）。

本机一次实测（RTX 4060 Laptop + qwen2.5-7b-q4_K_M，Ollama）：

| 场景 | load_ms | first_token_ms | ready_s |
| --- | ---: | ---: | ---: |
| 冷（先卸载） | 6062.3 | 6274.1 | 8.7 |
| 热（已驻留） | 7.6 | 43.2 | 3.7 |

同一台机器、同一份权重，首字相差约 145 倍，差别只来自权重是否在显存里。**任何跨部署的对比都必须先声明这一点**，否则测到的是冷热差异而不是部署方式的差异。

## 查看实验结果

完整示例每次保存时都会在 `results/` 下新建独立目录。目录名中的时间对应创建目录的时刻。分析正式阶段时请使用 `summary.json` 中的起止时间。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 实验配置，包含提示词原文。分享结果前请检查是否含有敏感信息。 |
| `requests.json` | `warmup` 和 `formal` 分别保存批次耗时和逐请求指标。跳过预热时 `warmup` 为 `null`。不保存模型回答正文。 |
| `summary.json` | 正式阶段的起止时间、成功率、吞吐量及各项延迟分布。 |
| `gpu.csv` | 预热和正式阶段的本机 GPU 样本。每行对应一次采样中的一张卡，包含时间、卡号、显存、利用率、温度、功耗和频率。 |

下面的命令读取最近写入的完整实验摘要，跳过只有 GPU 记录的目录。比较指定实验时，可直接将 `$dir` 设为该次输出的目录路径。

```powershell
$summary = Get-ChildItem -Path ./results/experiment_*/summary.json -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $summary) { throw "No experiment summary found." }
$dir = $summary.DirectoryName
$dir
$s = Get-Content -Raw -Encoding UTF8 "$dir/summary.json" | ConvertFrom-Json
$s | Format-List total_requests, successful_requests, success_rate, elapsed_s, requests_per_second, output_tokens_per_second
$s.ttft | Format-List count, mean, median, p95, p99
$r = Get-Content -Raw -Encoding UTF8 "$dir/requests.json" | ConvertFrom-Json
$r.formal.results | Format-Table success, error_type, done_reason, cached_tokens, output_tokens
Import-Csv "$dir/gpu.csv" | Select-Object -First 5 |
    Format-Table timestamp, gpu_index, memory_used_mib, utilization_pct, temperature_c, power_w
```

### 如何解读指标

| 字段 | 计算口径 |
| --- | --- |
| `success_rate` | 正式成功数除以正式请求总数。1.0 表示 100%。 |
| `provider`、`deployment` | 本次实验使用的协议和部署标签。比较任意两组结果前先核对这些字段。 |
| `formal_started_at`、`formal_ended_at` | 正式阶段的起止时刻，带时区。GPU 采样按这两个时刻筛选。 |
| `elapsed_s` | 从第一个正式请求开始执行到最后一个结束的实际时长，包含失败请求占用的时间。 |
| `requests_per_second` | 正式成功数除以 `elapsed_s`，单位为请求/秒。 |
| `output_tokens_per_second` | 成功请求的输出 token 总数除以 `elapsed_s`。任一成功请求缺少输出计数时返回 `null`。 |
| `timing.ttft_ms` | 发起请求到收到第一段非空文本的毫秒数，近似首 token 延迟。 |
| `timing.tpot_ms` | 首末非空文本到达时间差除以 `output_tokens - 1`。至少需要两段文本和两个输出 token，单位为毫秒/token。 |
| `itl_p50_ms`、`itl_p95_ms`、`itl_max_ms` | 相邻非空文本块到达间隔的中位数、P95 与最大值。一个块可能包含多个 token，因此它描述"流是否均匀"，与 TPOT 的每 token 均值互补；少于两个文本块时留空。 |
| `timing.client_duration_ms` | 从客户端发起请求到读到完成标记或判定失败，不含在客户端等待并发名额的时间。 |
| `server_duration_ms`、`load_duration_ms`、`prefill_duration_ms`、`decode_duration_ms` | 服务端报告的总耗时、加载耗时、输入处理耗时和输出生成耗时，均已换算为毫秒。 |

举例来说，6 次正式请求都成功，每次输出 256 个 token，总用时 33.106 秒，则输出吞吐量约为 `1536 / 33.106 = 46.40 tokens/s`。并发测试仍然使用整批经过的时间作为分母。

- **延迟分布**只统计正式成功请求中可用的观测值。每项指标单独记录 `count`，保留 0，忽略 `null`。标准差为样本标准差，少于两个有效值时为 `null`。
- **P95 和 P99** 使用最近秩法。只有 6 个有效值时，两者都会取到最大值。默认配置适合检查流程，评估尾延迟需要扩大样本量并重复测量。
- **缓存和预热**会影响首段文本延迟。比较两次实验时同时查看 `load_duration_ms`、`prompt_tokens` 和 `cached_tokens`。一个文本块可能包含多个 token，`text_chunks` 不能代替 `output_tokens`。
- **GPU 数据**包含本机其他进程的负载。分析正式阶段时，先统一时区，再按 `formal_started_at` 和 `formal_ended_at` 筛选样本，多卡按 `gpu_index` 分组。修改服务地址后，采样仍发生在运行脚本的机器上。

## 排查问题

| 现象 | 检查方法 |
| --- | --- |
| `ModuleNotFoundError` | 核对解释器路径，在仓库根目录执行 `python -m pip install -e ".[test]"`。 |
| `network_error` 或 `http_error` | 用 `ollama list` 检查服务和模型，核对示例的地址、端口及服务端日志。 |
| `timeout` | 查看冷启动耗时、并发度和单次请求的 `timeout_s`。 |
| `stream_error` 或 `invalid_response` | 服务端在流中返回错误，或返回行无法解析为预期的 JSON 对象。检查服务端日志和接口路径 `/api/generate`。 |
| `incomplete_stream` 或 `empty_response` | 前者缺少完成标记，后者在结束前没有返回非空文本。 |
| `done_reason` 为 `length` | 达到生成长度上限。已有文本且正常收到结束标记时仍可计为成功，回答可能被截断。 |
| 无法运行 `nvidia-smi` | 先用单请求或 `local_benchmark.py` 测试推理服务。这两个入口不启动 GPU 采样。 |

## 代码结构

一次扫描的调用链：

```
配置（CLI / YAML / 表单）
  → 校验与展开轮次        matrix.py
  → 发请求、解析流        client.py      ← 计时 metrics.py
  → 限并发、记时间轴      runner.py
  → 采 GPU、拍环境        monitoring/ · environment.py
  → 逐轮聚合、算 goodput  aggregate.py · stats.py
  → 落盘与报告            storage.py · report.py
```

| 模块 | 职责 |
| --- | --- |
| `client.py` | 一次请求：Ollama 原生接口与 OpenAI 兼容接口，解析流、统一失败分类、记录逐请求时间轴 |
| `metrics.py` | 纯计时：TTFT、TPOT、客户端总耗时、文本块间隔分位数 |
| `runner.py` | 一个批次：信号量限并发、保留派发顺序、记录批次实际经过时间 |
| `experiment.py` | 单轮实验：预热 + 正式 + 监控的完整生命周期（v0.2.0 的入口，保持可用） |
| `matrix.py` | 并发扫描：展开轮次、按重复轮换顺序、逐轮采样、可中途停止 |
| `campaign.py` | 多部署矩阵：同一负载串到多个目标，每个目标独立落盘 |
| `aggregate.py` | 跨轮聚合：按并发度取中位数/极值，计算 goodput |
| `stats.py` | 单批统计：成功率、吞吐、分位数（最近秩法） |
| `startup.py` | 启动测量：就绪时间、首字、服务端自报加载耗时、冷热判定 |
| `environment.py` | 机器与服务快照：GPU、驱动、模型驻留、主机负载 |
| `monitoring/` | `nvidia-smi` 采样与解析 |
| `storage.py` / `store.py` | 结果文件（JSON/CSV）与任务索引（SQLite） |
| `api.py` | HTTP 接口：建任务、查进度、停止、摘要、报告、对照 |
| `report.py` | 自包含 HTML 报告：内联 SVG 图表，无脚本无外链 |
| `config_file.py` | YAML 配置（同时接受设计稿的嵌套写法与扁平写法） |
| `launcher.py` | 一键启动：检查或启动推理服务、起界面、开浏览器、只关自己起的进程 |
| `compare.py` | 多任务对照与不可比因素披露 |
| `__main__.py` | 命令行入口（`launch` / `serve` / `preview` / `run` / `startup` / `compare`） |
| `tools/plot_sweep.py` | 独立画图脚本：吞吐、TTFT/TPOT、延迟分位数、请求时间轴叠加 GPU 利用率 |

## 还没做的

| 项 | 说明 |
| --- | --- |
| **远程服务器资源采集** | 目前只采运行脚本这台机器。指向远端地址时，报告会标注网络路径，但不声称对方的 GPU 数据 |
| 跨任务的 GPU 趋势汇总 | 单次扫描内可以按轮画利用率曲线；还没有把多次实验的 GPU 曲线并到一张时间轴上 |
| Vue 迁移 | 故意没有做，触发条件写在上面"为什么不用 Vue 3 + Vite"一节 |
| 原始数据发布 | `results/` 不在仓库里，实验数据目前只在本机 |
