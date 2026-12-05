@echo off
rem Demo launcher for Windows. Usage:
rem   demo\run_demo.bat                      (no API key: step 2 is skipped for new inputs)
rem   demo\run_demo.bat C:\path\to\key.txt   (text file that holds the Anthropic API key)
cd /d "%~dp0.."
python -m pip install -q -r demo\requirements.txt
if errorlevel 1 (
  echo.
  echo [!] Could not install packages. Check that Python 3.10+ is installed and on PATH.
  pause
  exit /b 1
)
if "%~1"=="" (
  python demo\app.py
) else (
  python demo\app.py --key-file "%~1"
)
pause
