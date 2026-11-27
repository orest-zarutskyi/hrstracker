@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
rem Test videos: DLC_Horse walk clips (~790 MB) + all 24 treadmill horses (~6.8 GB), folder test_videos in data_root
"%~dp0..\dlc_env\python\python.exe" "%~dp0scripts\download_test_videos.py" --treadmill-all %*
echo.
pause
