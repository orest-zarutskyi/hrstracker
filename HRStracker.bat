@echo off
cd /d "%~dp0"
rem full DeepLabCut env (dlc_env) if present, otherwise the light .venv (window, solver, PFERD markers)
if exist "%~dp0dlc_env\python\pythonw.exe" (
  start "" "%~dp0dlc_env\python\pythonw.exe" "%~dp0horse_v2\app\horse_app.py"
) else if exist "%~dp0.venv\Scripts\pythonw.exe" (
  start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0horse_v2\app\horse_app.py"
) else (
  echo No Python environment yet. Run setup.bat first.
  pause
)
