@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%ROOT%booth_vision\gaze"
python gaze_tracker.py %*
pause
