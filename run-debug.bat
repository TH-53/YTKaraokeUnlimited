@echo off
cd /d "%~dp0"
rem Same as run.bat, but with a visible console: use this when something does not work.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" launcher.py
) else if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" launcher.py
) else (
  echo Start run.bat once first.
)
echo.
echo Logs: %~dp0logs
pause
