@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%~dp0booth_vision\gaze"
python find_cameras.py
pause
