@echo off
echo MR热测量系统 - 安装和运行脚本
echo ==============================
echo.

REM CI only tests 3.11. Refuse older interpreters. Do not reuse an old venv.
REM Always call venv\Scripts\python.exe. A missing activate.bat must not
REM install packages into the system Python. Also require a separate
REM prefix: a leftover interpreter with sys.prefix == sys.base_prefix
REM would install into the system Python.

where python >nul 2>&1
if errorlevel 1 (
    echo Python not found. Install Python 3.11 or later. CI only tests 3.11.
    pause
    exit /b 1
)

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo Python 3.11 or later is required. CI only tests 3.11.
    pause
    exit /b 1
)

if exist "venv\Scripts\python.exe" goto :check_venv
if exist "venv" (
    echo venv exists but venv\Scripts\python.exe is missing. Delete the venv folder and run this script again.
    pause
    exit /b 1
)

echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Failed to create the virtual environment.
    pause
    exit /b 1
)
if not exist "venv\Scripts\python.exe" (
    echo The virtual environment has no venv\Scripts\python.exe. Delete the venv folder and run this script again.
    pause
    exit /b 1
)
goto :venv_ready

:check_venv
venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo Existing venv is not Python 3.11 or later. Delete the venv folder and run this script again.
    pause
    exit /b 1
)

:venv_ready
venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)"
if errorlevel 1 (
    echo The venv Python has no separate prefix, so packages would install into the system Python. Delete the venv folder and run this script again.
    pause
    exit /b 1
)

echo Installing dependencies with the venv Python...
venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 (
    echo Failed to upgrade pip. Check the network and the pip index first. If it still fails, delete the venv folder and run this script again.
    pause
    exit /b 1
)
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo ===================================================================
echo Starting MR Thermometry application...
echo ===================================================================
echo.
venv\Scripts\python.exe run.py
if errorlevel 1 (
    echo The application exited with an error.
    pause
    exit /b 1
)

pause
