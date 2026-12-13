@echo off
rem One-click setup + start for Windows. Double-click this file (or run it in a terminal).
cd /d "%~dp0backend"

set PY=python
py -3.12 --version >nul 2>nul && set PY=py -3.12
if "%PY%"=="python" py -3.11 --version >nul 2>nul && set PY=py -3.11
if "%PY%"=="python" py -3 --version >nul 2>nul && set PY=py -3

echo Using: %PY%
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Could not create the virtual environment. Install Python 3.12 from python.org and tick "Add python.exe to PATH". & pause & exit /b 1 )
)

echo Installing packages (first time takes a few minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 ( echo Package install failed. Try Python 3.12 and delete the backend\.venv folder first. & pause & exit /b 1 )

echo.
echo Starting AI Otoscope on http://localhost:8000  (press Ctrl+C to stop)
start "" http://localhost:8000
".venv\Scripts\python.exe" app.py
pause
