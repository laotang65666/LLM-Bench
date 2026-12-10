@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem This file is deliberately ASCII only. cmd.exe reads batch files in the
rem console codepage, so Chinese comments here would be parsed as commands
rem on a non UTF-8 console. Chinese messages come from the Python side.

if not exist ".venv\Scripts\python.exe" (
  echo [LLM-Bench] .venv not found. See USAGE.md section 0 to create it.
  pause
  exit /b 1
)

set "PYTHONIOENCODING=utf-8"

rem Where the weights live on this machine. Edit or delete this line when
rem copying the project elsewhere; OLLAMA_MODELS also works.
if exist "E:\LLM-Lab\models\ollama" set "LLM_BENCH_MODELS=E:\LLM-Lab\models\ollama"

set "LAUNCH_ARGS="
if defined LLM_BENCH_MODELS set "LAUNCH_ARGS=--models-dir "%LLM_BENCH_MODELS%""

rem Add --parallel 2 to LAUNCH_ARGS to default to real concurrency.
".venv\Scripts\python.exe" -m llm_bench launch %LAUNCH_ARGS%

echo.
echo [LLM-Bench] service stopped. Press any key to close this window.
pause >nul
