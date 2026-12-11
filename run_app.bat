@echo off
setlocal
title FruitFreshnessAI - Research Console
cd /d "%~dp0"

rem Prefer the project virtual environment; fall back to python on PATH.
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

"%PYTHON%" -c "import gradio, onnxruntime, sklearn, pandas, PIL" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Python or the required packages were not found.
    echo Install dependencies with:
    echo     "%PYTHON%" -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

set "GRADIO_ANALYTICS_ENABLED=False"
set "PYTHONUTF8=1"

rem Automated checks can set FFAI_NO_BROWSER=1 to suppress the browser.
set "INBROWSER=True"
if /I "%FFAI_NO_BROWSER%"=="1" set "INBROWSER=False"

echo.
echo FruitFreshnessAI - premium research console (Gradio)
echo The browser opens automatically when the server is ready.
echo Close this window to stop the server and free the port.
echo.

"%PYTHON%" -c "import app; app.launch_app(inbrowser=%INBROWSER%)"

if errorlevel 1 (
    echo.
    echo [ERROR] The server stopped unexpectedly.
    pause
)
endlocal
