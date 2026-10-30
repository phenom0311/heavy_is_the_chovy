@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%~dp0booth_vision\viewer"
start "" http://127.0.0.1:7861
python gaze_viewer.py
pause
