@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo 找不到 .venv。先按 USAGE.md 第 0 节建好环境再运行本脚本。
  pause
  exit /b 1
)

rem 权重目录只在这台机器上这样放；换机器时改下面这一行，或删掉让它用 OLLAMA_MODELS
set "LAUNCH_ARGS="
if exist "E:\LLM-Lab\models\ollama" set "LAUNCH_ARGS=--models-dir E:/LLM-Lab/models/ollama"

rem 想默认测真并行，就把 --parallel 2 也加进 LAUNCH_ARGS
".venv\Scripts\python.exe" -m llm_bench launch %LAUNCH_ARGS%

pause
