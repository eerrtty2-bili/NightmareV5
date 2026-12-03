@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set PYTHONIOENCODING=utf-8
"C:\Python314\python.exe" -X utf8 chat_cli.py %*
pause
