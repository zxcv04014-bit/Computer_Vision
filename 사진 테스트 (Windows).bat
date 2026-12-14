@echo off
rem K or J? street classifier launcher for Windows
cd /d "%~dp0"

set "RUNNER="
if exist ".venv\Scripts\python.exe" set "RUNNER=.venv\Scripts\python.exe"
if not defined RUNNER if exist "..\venv\Scripts\python.exe" set "RUNNER=..\venv\Scripts\python.exe"
if defined RUNNER goto run

echo First run: installing packages (this can take a few minutes)...
python -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
set "RUNNER=.venv\Scripts\python.exe"

:run
"%RUNNER%" web_app.py %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong. Check the message above.
pause
exit /b 1
