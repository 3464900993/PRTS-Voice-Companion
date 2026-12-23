@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
cd /d "%ROOT%"

if exist "%ROOT%scripts\notices\setup_antivirus.txt" type "%ROOT%scripts\notices\setup_antivirus.txt"
if "%~1"=="" (
    if exist "%ROOT%scripts\notices\press_any_key.txt" type "%ROOT%scripts\notices\press_any_key.txt"
    pause >nul
)

set "BOOTSTRAP_EXE="
set "BOOTSTRAP_ARGS="
call :find_python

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
"%BOOTSTRAP_EXE%" %BOOTSTRAP_ARGS% "%ROOT%scripts\setup_envs.py" %*
pause
exit /b %ERRORLEVEL%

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
