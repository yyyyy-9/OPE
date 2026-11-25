@echo off
setlocal
set "OPE_APP_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0python_backend\src"
if defined OPE_PYTHON goto run
if exist "%~dp0.venv-cpu\Scripts\python.exe" set "OPE_PYTHON=%~dp0.venv-cpu\Scripts\python.exe"
if defined OPE_PYTHON goto run
if exist "%~dp0python_backend\.venv\Scripts\python.exe" set "OPE_PYTHON=%~dp0python_backend\.venv\Scripts\python.exe"
if defined OPE_PYTHON goto run
for /f "usebackq delims=" %%P in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-workbench.ps1" -NoBrowser -PythonPathOnly`) do set "OPE_PYTHON=%%P"
if not defined OPE_PYTHON exit /b 3
:run
"%OPE_PYTHON%" -B -m ope_optics %*
exit /b %errorlevel%
