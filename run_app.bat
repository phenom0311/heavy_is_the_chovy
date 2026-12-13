@echo off
rem Booth gaze radar - new web app
cd /d %~dp0
call env.bat
start "" http://127.0.0.1:8000
python web\server.py
pause
