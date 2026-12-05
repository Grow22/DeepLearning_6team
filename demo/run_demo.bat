@echo off
rem Demo launcher for Windows. It keeps its own Python environment in .venv,
rem so the Python you use for other work is not changed.
rem Usage (from anywhere):
rem   demo\run_demo.bat                      (no API key: step 2 is skipped for new inputs)
rem   demo\run_demo.bat C:\path\to\key.txt   (text file that holds the Anthropic API key)
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install

set "BASEPY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "BASEPY=python"
if not defined BASEPY py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "BASEPY=py -3"
if not defined BASEPY goto nopython
echo Creating a private Python environment in .venv (first time only) ...
%BASEPY% -m venv .venv
if errorlevel 1 goto nopython

:install
echo Installing packages (the first time takes a few minutes) ...
"%PY%" -m pip install -q --disable-pip-version-check -r demo\requirements.txt
if errorlevel 1 goto nopip
if "%~1"=="" (
  "%PY%" demo\app.py
) else (
  "%PY%" demo\app.py --key-file "%~1"
)
pause
exit /b 0

:nopython
echo [!] Python 3.10 or newer is needed. Install it from python.org and tick "Add python.exe to PATH".
pause
exit /b 1

:nopip
echo [!] Could not install packages. Check the internet connection and run this again.
pause
exit /b 1
