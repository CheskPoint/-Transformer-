@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B -X utf8 "迭代\GroceryViT_F42-Attention_v5\launch.py"
if errorlevel 1 pause
