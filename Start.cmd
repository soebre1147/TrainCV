@echo off
cd /d "%~dp0"
if exist "release\TrainCV.exe" (
  start "" "release\TrainCV.exe"
  exit /b
)
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "app\main.py"
) else (
  python "app\main.py"
)
if errorlevel 1 pause
