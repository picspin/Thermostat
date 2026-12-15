@echo off
echo MR热测量系统 - 安装和运行脚本
echo ==============================
echo.

REM CI only tests 3.11. Refuse older interpreters. Do not reuse an old venv.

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
goto :venv_ready

:check_venv
venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo Existing venv is not Python 3.11 or later. Delete the venv folder and run this script again.
    pause
    exit /b 1
)

:venv_ready
call venv\Scripts\activate.bat

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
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
python run.py

pause
