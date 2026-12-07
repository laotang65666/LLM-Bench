# LLM-Bench

LLM-Bench 用于测量大模型推理服务的性能。当前版本（M1）可以向已部署的 Ollama 服务发送一次流式请求，在终端输出一份 JSON 指标报告。模型由使用者部署和启动。批量压测、GPU 监控和自动生成图表尚未接入本工程。

## 回到已有工作区

关机或关闭终端后，项目文件和虚拟环境仍在磁盘上。用 PowerShell 进入仓库根目录，按实际位置修改第一行。

```powershell
Set-Location E:/LLM-Lab/LLM-Bench -ErrorAction Stop
code .
```

在 VS Code 里选择“终端 → 新建终端”，确认打开的是 PowerShell，在该终端运行以下命令。若当前解释器已指向本项目的虚拟环境，可跳过激活。

```powershell
./.venv/Scripts/Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pytest -q
```

解释器路径应以 `LLM-Bench/.venv/Scripts/python.exe` 结尾。若不方便激活，直接运行 `./.venv/Scripts/python.exe -m pytest -q`。离线测试无需启动 Ollama，也无需 GPU。

## 首次安装

在仓库根目录使用 Python 3.12 或更高版本。下面的 Windows 示例用 3.12 建立环境，已有可用的 `.venv` 时无需重新创建。

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
```

可编辑安装让测试和示例直接使用 `src/llm_bench` 下的代码。`[test]` 会同时安装 pytest。

## 发送一次真实请求

先确保本机 Ollama 服务在 `http://127.0.0.1:11434` 上运行。用 `ollama list` 确认服务能找到 `qwen2.5:7b-instruct-q4_K_M`。若使用其他模型或地址，请先修改 `examples/one_request.py` 中的 `model` 或 `base_url`。

```powershell
ollama list
python ./examples/one_request.py
$LASTEXITCODE
```

示例向 `/api/generate` 发送流式 POST 请求，提示词为“请用300字左右介绍计算机操作系统的主要功能。”，温度为 0，最多输出 256 个 token，整次请求限时 180 秒。示例打印指标，不自动保存回答或结果文件。成功退出码为 0，已处理的请求失败返回 1，具体原因见 `error_type`。

## 如何读结果

| JSON 字段 | 含义 |
| --- | --- |
| `success`、`error_type`、`done_reason` | 请求是否成功、失败类别、服务端结束原因。`length` 表示达到生成长度限制，仍可算作成功请求，回答可能未说完。 |
| `timing.ttft_ms` | 从发起请求到收到第一段非空文本的时间，近似首 token 延迟。 |
| `timing.tpot_ms` | 首末非空文本的时间差除以 `output_tokens - 1`，单位为毫秒/token。至少需要两段文本和大于 1 的实际输出数。 |
| `timing.client_duration_ms` | 客户端从发起请求到读到完成标记或判定失败的时间，包含等待。 |
| `text_chunks`、`last_text_ms` | 非空文本块数和最后一段文本的到达时间。一个块可以包含多个 token。 |
| `prompt_tokens`、`cached_tokens`、`output_tokens` | 服务端报告的输入、缓存命中和实际输出 token 数。 |
| `server_duration_ms`、`load_duration_ms`、`prefill_duration_ms`、`decode_duration_ms` | 服务端报告的总耗时、模型加载、提示词处理和输出生成耗时，均已从纳秒换算成毫秒。 |

`null` 表示缺失或无法计算，0 是有效观测值。比较不同请求时同时检查加载时间和缓存命中数。模型是否已驻留、提示词是否复用都会影响首段文本延迟。

## 常见失败

- `network_error` 或 `http_error` 时，检查服务地址、端口、模型名称和服务端日志。
- `timeout` 表示请求超时，检查加载耗时和超时设置。
- `stream_error` 表示流中有错误消息。`invalid_response` 表示返回行无法解析为预期的 JSON 对象。
- `incomplete_stream` 表示读到流末尾仍未收到完成标记。`empty_response` 表示收到完成标记但没有非空文本。
