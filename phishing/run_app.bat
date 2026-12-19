@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   PhishGuard AI v2.0 - Universal Phishing Checker
echo ==================================================

set "PY_EXE="

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=.venv\Scripts\python.exe"
    )
)

if not defined PY_EXE (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PY_EXE=python"
        )
    )
)

if not defined PY_EXE (
    if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" -c "import streamlit" >nul 2>&1
        if not errorlevel 1 (
            set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] Could not find a Python environment with Streamlit installed.
    echo Please run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo Launching PhishGuard AI with: %PY_EXE%
echo.
"%PY_EXE%" -m streamlit run app.py
pause
