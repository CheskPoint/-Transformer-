@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "%~dp0..\..\.venv\Scripts\python.exe" (
 echo Missing .venv - see docs\USER_GUIDE.md
 pause
 exit /b 1
)
"%~dp0..\..\.venv\Scripts\python.exe" -u start_app.py check
if errorlevel 1 pause
