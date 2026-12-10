# 怎么用

面向"我自己一周后回来还能照着做"的操作手册。所有命令在 **PowerShell** 里、仓库根目录 `E:\LLM-Lab\LLM-Bench` 下执行。

---

## 0. 每次开工先确认三件事

```powershell
Set-Location E:\LLM-Lab\LLM-Bench
./.venv/Scripts/Activate.ps1
python -c "import sys; print(sys.executable)"
```

第二条命令要输出 `E:\LLM-Lab\LLM-Bench\.venv\Scripts\python.exe`。不是这个路径就说明没激活，后面全部会失败。

**模型和服务**：权重在 `E:\LLM-Lab\models\ollama`，必须用这个目录启动 Ollama，否则 `ollama list` 看不到 qwen2.5。

```powershell
Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue
```

- 有监听：先 `ollama list` 核对模型是否在里面。只有 `bge-m3` 说明用的是默认模型目录，**下面重新开一个**。
- 没有监听：新开一个 PowerShell 窗口，粘贴并保持窗口开着：

```powershell
$env:OLLAMA_MODELS = "E:/LLM-Lab/models/ollama"
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_NUM_PARALLEL = "2"     # 1 = 排队，2 以上才是真并行，结论完全相反
ollama serve
```

**并行度必须记住你设的是几**，跑完要写进报告（界面里有"服务端并行度"这一栏）。

---

## 1. 一键启动（推荐）

Windows 上直接双击仓库根目录的 **`start.cmd`**。等价于命令行：

```powershell
./.venv/Scripts/python.exe -m llm_bench launch
```

这一条会做四件事，然后把界面地址打印出来：

1. 检查 11434 上有没有已经跑着的 Ollama，有就复用；
2. 没有就用 `--models-dir` 指定的权重目录起一个，并等它就绪；
3. 起界面服务，1.5 秒后自动打开浏览器；
4. 按 `Ctrl+C`（或关掉窗口）时，只关闭这次自己起的 Ollama，不碰你原有的服务。

常用参数：

| 参数 | 作用 |
| --- | --- |
| `--models-dir E:/LLM-Lab/models/ollama` | 起 Ollama 时用的权重目录（`start.cmd` 里已对这台机器设好） |
| `--parallel 2` | 起 Ollama 时的 `OLLAMA_NUM_PARALLEL`；不给就用 Ollama 默认（1，即排队） |
| `--port 8123` | 界面端口，默认 8123 |
| `--ollama-port 11434` | 推理服务端口 |
| `--no-ollama` | 只管界面，不碰推理服务 |
| `--no-browser` | 不自动开浏览器 |

启动后会打印一段提示，包含服务里现有模型列表。**如果列表里没有你要的模型，它会给出两条出路**：停掉现有服务让本命令代管，或者换端口让两个实例并存。最常见的两个原因就是权重目录不对，或者 11434 上跑的是另一个只装了 `bge-m3` 的实例。

另外，提交任务前界面会先问一次服务能不能供这个模型：服务没应答、或模型不在列表里，都会直接返回 422 并说明现有模型，**不会先建一个注定失败的任务**。确有必要跳过检查时，请求体加 `"probe": false`。

## 2. 用界面（手动起服务）

不想让脚本代管服务时，两个终端各起一个：先按第 0 步起 Ollama，再单独起界面：

```powershell
./.venv/Scripts/python.exe -m llm_bench serve --port 8123
```

浏览器打开 <http://127.0.0.1:8123/>。

1. 左边"任务类型"选 **并发扫描 sweep**；
2. 服务地址填 `http://127.0.0.1:11434`，模型填 `qwen2.5:7b-instruct-q4_K_M`；
3. 部署标签填 `host`（换成容器时填 `docker-host` / `docker-bridge`）；
4. **服务端并行度填你启动 Ollama 时设的数字**；
5. 并发档位 `1,2,4`，重复 `3`，每轮请求 `6`，每轮预热 `1`；
6. 想算 goodput 就填 TTFT 目标 `1000` 和 TPOT 目标 `50`（两个都填才生效）；
7. 点 **开始**。

右边出现任务行，进度 `3/9` 表示 9 轮里跑完 3 轮。跑完点那一行：两张曲线、逐档位表、右上"导出报告"下载单文件 HTML。

勾选两条记录（或直接开 `/?compare=id1,id2`）看并排对照，下面会列出"哪些字段不一致、哪些根本没记录"。

---

## 3. 不想开界面：三条命令

```powershell
# 先看要跑多少轮、多少请求，不联网不写文件
./.venv/Scripts/python.exe -m llm_bench preview --concurrency 1,2,4 --repeats 3 --requests 6

# 真跑
./.venv/Scripts/python.exe -m llm_bench run --concurrency 1,2,4 --repeats 3 --requests 6 `
    --deployment host --server-parallel 2 --ttft-slo 1000 --tpot-slo 50

# 写进 YAML 更省事（见 examples/sweep.yaml）
./.venv/Scripts/python.exe -m llm_bench run --config ./examples/sweep.yaml
```

启动测量（冷 / 热首字）：

```powershell
./.venv/Scripts/python.exe -m llm_bench startup --unload-first   # 冷：先卸模型
./.venv/Scripts/python.exe -m llm_bench startup                  # 热：模型已驻留
```

对照两个已完成的扫描目录：

```powershell
./.venv/Scripts/python.exe -m llm_bench compare ./results/sweep_AAA ./results/sweep_BBB
```

---

## 4. 45 轮矩阵（三组部署对照）

界面里任务类型选 **45 轮矩阵（多部署）**，填三行目标（标签 + 地址），底部会显示 `3 × 5 × 3 = 45 轮`。

**别一上来就跑全量。** 先按这个规模验证参数（约 7 分钟）：

| 字段 | 先验证 | 正式跑 |
| --- | --- | --- |
| 并发档位 | `1,2` | `1,2,4,8,16` |
| 重复次数 | `1` | `3` |
| 每轮请求 | `2` | `16` |

确认没问题再改成正式参数。本机单轮 16 条请求约 100 秒，45 轮接近 75 分钟；中途可停，已完成的组不会丢。

---

## 5. 结果在哪

```
results/
├── sweep_20261210_153155_xxxx/     一次扫描
│   ├── config.json                 参数（含并行度、阈值）
│   ├── rounds.json                 逐轮、逐请求记录
│   ├── summary.json                按并发度聚合
│   ├── environment.json            跑前跑后的机器与服务快照
│   └── gpu.csv                     采样，round_index 标明属于哪轮
├── startup_20261210_134153_xxxx/   一次启动测量
│   ├── config.json / startup.json / environment.json
└── campaign_20261210_153445_xxxx/  一次 45 轮矩阵
    ├── campaign.json               计划、进度、各目标摘要
    └── sweep_*/                    每个目标一个独立扫描
```

`results/runs.db` 是任务索引（界面列表用），删掉不影响结果文件。

---

## 6. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `ollama list` 里没有 qwen2.5 | Ollama 用了默认模型目录。按第 0 步带 `OLLAMA_MODELS` 重启 |
| 提交时就报 `422 … 上没有 qwen2.5…` | 这是好事：提交前会先问一次服务，发现没有这个模型就不启动任务。按提示停掉现有服务重起，或换 `--ollama-port` |
| 任务列表显示 `失败`、进度 `0/9` | 点开那一行看红色原因；现在会带上 HTTP 状态码与响应正文，例如 `http_error (HTTP 404: model not found)` |
| 并发 4 报"每轮请求数要 ≥ 最高并发档位" | 把每轮请求数提到 ≥ 最大档位 |
| 并发升高但吞吐不涨、TTFT 暴涨 | 服务端 `OLLAMA_NUM_PARALLEL=1`，这是排队不是并行 |
| 启动时提示 `8123 已经有服务在跑` | 上一次的窗口没关。关掉它，或 `--port 8124` 换端口；脚本不会再重叠启动 |
| 想中途停 | 界面点"停止"，或 `POST /runs/{id}/stop`；当前轮跑完才停 |
| 图表不显示 | 刷新页面；若页面底部出现黄色"脚本错误"提示，把整句发我 |

---

## 7. 每次跑完要记的四件事

写进实验记录，否则数据无法解释：

1. **模型名与量化**（`qwen2.5:7b-instruct-q4_K_M`）
2. **服务端并行度**（`OLLAMA_NUM_PARALLEL`）
3. **goodput 阈值**（TTFT / TPOT / 成功率）
4. **部署标签与 GPU**（`host` / `docker-bridge`，RTX 4060 Laptop 或 3090）

这四项都在 `config.json` 和 `environment.json` 里，报告页也会列出来。
