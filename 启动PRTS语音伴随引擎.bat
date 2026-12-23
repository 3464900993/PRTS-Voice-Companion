@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%"

rem Fast path: check both isolated environments are ready
set "ENV_READY=1"
if not exist "%ROOT%.venv-main\Scripts\python.exe" set "ENV_READY=0"
if not exist "%ROOT%.venv-main\Lib\site-packages\PySide6" set "ENV_READY=0"
if not exist "%ROOT%.venv-main\Lib\site-packages\paddleocr" set "ENV_READY=0"
if not exist "%ROOT%.venv-tts\Scripts\python.exe" set "ENV_READY=0"
if not exist "%ROOT%.venv-tts\Lib\site-packages\kokoro" set "ENV_READY=0"
if not exist "%ROOT%.venv-tts\Lib\site-packages\torch" set "ENV_READY=0"

rem If bundled VLM weights exist locally, ensure VLM deps are also present in .venv-tts
if exist "%ROOT%models\InternVL2.5-1B\config.json" (
    if not exist "%ROOT%.venv-tts\Lib\site-packages\transformers" set "ENV_READY=0"
    if not exist "%ROOT%.venv-tts\Lib\site-packages\torchvision" set "ENV_READY=0"
    if not exist "%ROOT%.venv-tts\Lib\site-packages\PIL" set "ENV_READY=0"
)

if "%ENV_READY%"=="1" goto :launch

chcp 65001 >nul
if exist "%ROOT%scripts\notices\first_run_antivirus.txt" type "%ROOT%scripts\notices\first_run_antivirus.txt"
if exist "%ROOT%scripts\notices\press_any_key.txt" type "%ROOT%scripts\notices\press_any_key.txt"
pause >nul

set "BOOTSTRAP_EXE="
set "BOOTSTRAP_ARGS="
call :find_python

if not defined BOOTSTRAP_EXE (
    where winget >nul 2>nul
    if not errorlevel 1 (
        if exist "%ROOT%scripts\notices\winget_install.txt" type "%ROOT%scripts\notices\winget_install.txt"
        winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
        call :find_python
    )
)

if not defined BOOTSTRAP_EXE (
    if exist "%ROOT%scripts\notices\no_python.txt" (
        type "%ROOT%scripts\notices\no_python.txt"
    ) else (
        echo [ERROR] Python 3.10~3.12 not found. Please install Python 3.12 and add it to PATH.
    )
    pause
    exit /b 1
)

echo [INFO] Python: "%BOOTSTRAP_EXE%" %BOOTSTRAP_ARGS%
"%BOOTSTRAP_EXE%" %BOOTSTRAP_ARGS% "%ROOT%scripts\setup_envs.py" --auto
if errorlevel 1 (
    if exist "%ROOT%scripts\notices\setup_failed.txt" (
        type "%ROOT%scripts\notices\setup_failed.txt"
    ) else (
        echo [ERROR] Environment setup failed. Please check the messages above.
    )
    pause
    exit /b 1
)

if exist "%ROOT%scripts\notices\launch_ready.txt" type "%ROOT%scripts\notices\launch_ready.txt"

:launch
if exist "%ROOT%.venv-main\Scripts\pythonw.exe" (
    start "" "%ROOT%.venv-main\Scripts\pythonw.exe" "%ROOT%run_app.py"
    exit /b 0
)
if exist "%ROOT%.venv-main\Scripts\python.exe" (
    start "" "%ROOT%.venv-main\Scripts\python.exe" "%ROOT%run_app.py"
    exit /b 0
)
echo [ERROR] .venv-main not found after setup. Please re-run setup.
pause
exit /b 1

:find_python
where py >nul 2>nul
if not errorlevel 1 (
    call :check_py "py" "-3.12"
    if defined BOOTSTRAP_EXE goto :eof
    call :check_py "py" "-3.11"
    if defined BOOTSTRAP_EXE goto :eof
    call :check_py "py" "-3.10"
    if defined BOOTSTRAP_EXE goto :eof
)
for %%D in (
    "%LocalAppData%\Programs\Python\Python312\python.exe"
    "%LocalAppData%\Programs\Python\Python311\python.exe"
    "%LocalAppData%\Programs\Python\Python310\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%ProgramFiles%\Python311\python.exe"
    "%ProgramFiles%\Python310\python.exe"
) do (
    if exist %%~D (
        call :check_py "%%~D" ""
        if defined BOOTSTRAP_EXE goto :eof
    )
)
for /f "delims=" %%P in ('where python 2^>nul') do (
    echo "%%P" | findstr /i "\\WindowsApps\\" >nul
    if errorlevel 1 (
        call :check_py "%%P" ""
        if defined BOOTSTRAP_EXE goto :eof
    )
)
goto :eof

:check_py
"%~1" %~2 -c "import sys; raise SystemExit(0 if (3,10)<=sys.version_info<(3,13) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "BOOTSTRAP_EXE=%~1"
    set "BOOTSTRAP_ARGS=%~2"
)
goto :eof
