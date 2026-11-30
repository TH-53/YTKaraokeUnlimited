@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title YTKaraoke Unlimited

rem ---- Started from inside the zip viewer? Then nothing next to this file exists yet.
echo %~dp0| findstr /i /c:"\Temp1_" /c:".zip\" >nul
if not errorlevel 1 goto :in_zip
if not exist "src\main.py" goto :in_zip

set "PYEXE="
call :find_python
if defined PYEXE goto :launch

echo.
echo  ============================================================
echo   First start / Erster Start
echo   Python is prepared automatically. No installation, no admin
echo   rights. Download: about 50 MB.
echo   Python wird automatisch vorbereitet. Keine Installation,
echo   keine Administratorrechte. Download: ca. 50 MB.
echo  ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1"
if errorlevel 1 goto :failed
call :find_python
if not defined PYEXE goto :failed

:launch
start "" "%PYEXE%" launcher.py
exit /b 0

:in_zip
echo.
echo  Please EXTRACT the whole zip file first (right-click - Extract All),
echo  then start run.bat from the new folder.
echo.
echo  Bitte zuerst die GANZE ZIP-Datei ENTPACKEN (Rechtsklick - Alle extrahieren)
echo  und run.bat danach aus dem neuen Ordner starten.
echo.
pause
exit /b 1

:failed
echo.
echo  Setup could not finish. See the message above, check your internet
echo  connection and start run.bat again. / Einrichtung nicht abgeschlossen.
echo.
pause
exit /b 1

:find_python
for %%D in (venv .venv) do (
  if not defined PYEXE if exist "%%D\Scripts\python.exe" (
    "%%D\Scripts\python.exe" -c "import sys" >nul 2>nul
    if not errorlevel 1 (
      if exist "%%D\Scripts\pythonw.exe" (set "PYEXE=%%D\Scripts\pythonw.exe") else (set "PYEXE=%%D\Scripts\python.exe")
    )
  )
)
exit /b 0
