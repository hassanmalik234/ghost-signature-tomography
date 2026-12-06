@echo off
setlocal
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2

echo Starting GHOST Web Studio on http://127.0.0.1:7860 ...
start "" http://127.0.0.1:7860

if exist "C:\Users\Riphah\anaconda3\python.exe" (
    "C:\Users\Riphah\anaconda3\python.exe" -m uvicorn web_app:app --host 127.0.0.1 --port 7860
) else (
    python -m uvicorn web_app:app --host 127.0.0.1 --port 7860
)

if errorlevel 1 (
    echo.
    echo GHOST Web Studio exited with an error. Check Python environment and dependencies.
    pause
)
