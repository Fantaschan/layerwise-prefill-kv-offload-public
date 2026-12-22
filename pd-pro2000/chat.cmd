@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set "PYEXE=python"
if exist "runtime\python.exe" set "PYEXE=runtime\python.exe"
"%PYEXE%" -u pd_demo.py --interactive
pause
