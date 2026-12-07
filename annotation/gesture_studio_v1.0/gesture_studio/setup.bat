@echo off
setlocal
cd /d "%~dp0"
py -3.11 --version
if errorlevel 1 goto :nopy
if not exist .venv\Scripts\python.exe (
    py -3.11 -m venv .venv
    if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto :fail
.venv\Scripts\python.exe cli.py download
if errorlevel 1 goto :fail
echo Setup complete. Run launch.bat.
pause
exit /b 0
:nopy
echo Install 64-bit Python 3.11 with the Python launcher from https://www.python.org/downloads/ and retry.
pause
exit /b 1
:fail
echo Setup failed. Read the error above and retry.
pause
exit /b 1
