@echo off
setlocal
cd /d "%~dp0"

if exist "C:\Users\Riphah\anaconda3\python.exe" (
    "C:\Users\Riphah\anaconda3\python.exe" main.py
) else (
    python main.py
)

if errorlevel 1 (
    echo.
    echo GHOST exited with an error. Check Python environment and dependencies.
    pause
)
