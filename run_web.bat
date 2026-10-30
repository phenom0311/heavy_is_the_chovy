@echo off
chcp 65001 >nul
call "%~dp0env.bat"
cd /d "%ROOT%web_demo"
start "" http://localhost:8000/booth_gaze_demo.html
python -m http.server 8000
