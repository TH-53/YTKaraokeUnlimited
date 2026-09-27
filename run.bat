@echo off
cd /d "%~dp0"

if exist venv\Scripts\pythonw.exe (
    start "" venv\Scripts\pythonw.exe src/main.py
) else if exist .venv\Scripts\pythonw.exe (
    start "" .venv\Scripts\pythonw.exe src/main.py
) else (
    start "" pythonw src/main.py
)