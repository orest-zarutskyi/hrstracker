@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Creates .venv (Python 3.12) with requirements.txt. Run once after cloning.
set "PYEXE="
where py >nul 2>nul && set "PYEXE=py -3.12"
if not defined PYEXE set "PYEXE=python"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Creating .venv ...
  %PYEXE% -m venv "%~dp0.venv" || goto :fail
)
"%~dp0.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || goto :fail
echo.
echo Done. Start the program with "HRStracker.bat".
pause
exit /b 0
:fail
echo.
echo Setup failed. Python 3.12 is needed: https://www.python.org/downloads/
pause
exit /b 1
