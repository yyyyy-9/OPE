@echo off
setlocal
cd /d "%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0start-workbench.ps1"
set "OPE_START_EXIT=%errorlevel%"
if "%OPE_START_EXIT%"=="0" exit /b 0
echo.
echo Optical Path Explorer could not start. The error is shown above.
echo Diagnostic file: %TEMP%\ope-launcher.log
pause
exit /b %OPE_START_EXIT%
