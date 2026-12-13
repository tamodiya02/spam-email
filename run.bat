@echo off
setlocal enabledelayedexpansion

REM ============================================================
REM  Spam Email Detector - Windows launcher
REM  First run: creates .venv, installs requirements, trains
REM  the model. Subsequent runs: just starts the server.
REM ============================================================

cd /d "%~dp0"

REM ---------- 1. Ensure Python is available ----------
where py >nul 2>&1
if !errorlevel! == 0 (
    set "PY=py -3"
) else (
    where python >nul 2>&1
    if !errorlevel! == 0 (
        set "PY=python"
    ) else (
        echo [error] Python is not installed or not on PATH.
        echo         Install Python 3.10 or newer from https://python.org
        pause
        exit /b 1
    )
)

REM ---------- 2. Ensure .venv exists ----------
if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment in .venv ...
    !PY! -m venv .venv
    if errorlevel 1 (
        echo [error] Failed to create .venv.
        pause
        exit /b 1
    )

    echo [setup] Installing dependencies from requirements.txt ...
    call ".venv\Scripts\activate.bat"
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [error] pip install failed.
        pause
        exit /b 1
    )
) else (
    call ".venv\Scripts\activate.bat"
)

REM ---------- 3. Ensure the trained model exists ----------
if not exist "data\processed\normalized.csv" (
    echo [setup] Building dataset ...
    python src\normalize.py
    if errorlevel 1 (
        echo [error] normalize.py failed.
        pause
        exit /b 1
    )
)

if not exist "models\naive_bayes.pkl" (
    echo [setup] Training model ...
    python src\train.py
    if errorlevel 1 (
        echo [error] train.py failed.
        pause
        exit /b 1
    )
)

REM ---------- 4. Run the Flask server ----------
echo.
echo ============================================================
echo  Spam Email Detector running at http://127.0.0.1:5000
echo  Press Ctrl+C to stop.
echo ============================================================
echo.
python src\app.py

endlocal
