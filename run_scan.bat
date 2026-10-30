@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%ROOT%booth_vision\scan"
python space_scan_app.py
pause
