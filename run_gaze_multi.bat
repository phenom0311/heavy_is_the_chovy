@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%~dp0booth_vision\gaze"
python multi_cam_tracker.py %*
pause
