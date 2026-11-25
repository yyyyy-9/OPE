@echo off
setlocal
cd /d "%~dp0"
if not exist ".pip-temp" mkdir ".pip-temp"
set "OPE_SETUP_PYTHON=%OPE_PYTHON%"
if defined OPE_SETUP_PYTHON goto check_python
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "..\start-workbench.ps1" -NoBrowser -PythonPathOnly -SetupPython > ".pip-temp\python-path.txt"
if errorlevel 1 exit /b 1
set /p OPE_SETUP_PYTHON=<".pip-temp\python-path.txt"
if not defined OPE_SETUP_PYTHON exit /b 1
:check_python
"%OPE_SETUP_PYTHON%" -c "import sys; assert sys.version_info[:2]==(3,13), 'The tested CPU lock requires Python 3.13'"
if errorlevel 1 exit /b 1
if not exist ".venv\Scripts\python.exe" "%OPE_SETUP_PYTHON%" -m venv .venv
if errorlevel 1 exit /b 1
set "TEMP=%CD%\.pip-temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
".venv\Scripts\python.exe" -m pip install -r requirements-cpu.lock.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --no-deps --no-build-isolation .
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m ope_optics --version
endlocal
