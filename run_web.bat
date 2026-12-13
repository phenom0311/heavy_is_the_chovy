@echo off
chcp 65001 >nul
call "%~dp0env.bat"
rem scan app (127.0.0.1:7860) starts minimized and shows in the web 'scan' tab
start "booth-scan" /min cmd /c "cd /d "%ROOT%booth_vision\scan" && python space_scan_app.py"
cd /d "%ROOT%web_demo"
start "" http://localhost:8000/booth_gaze_demo.html
python -m http.server 8000
