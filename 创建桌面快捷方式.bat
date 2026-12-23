@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"
if exist "%ROOT%.venv-main\Scripts\pythonw.exe" (
    "%ROOT%.venv-main\Scripts\pythonw.exe" "%ROOT%scripts\create_desktop_shortcut.py"
    exit /b %ERRORLEVEL%
)
if exist "%ROOT%.venv-main\Scripts\python.exe" (
    "%ROOT%.venv-main\Scripts\python.exe" "%ROOT%scripts\create_desktop_shortcut.py"
    exit /b %ERRORLEVEL%
)
echo [ERROR] .venv-main not found in %ROOT%
pause
