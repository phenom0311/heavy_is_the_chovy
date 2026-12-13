@echo off
setlocal
rem Booth gaze radar - new web app
cd /d "%~dp0"
call env.bat
if /i "%~1"=="--offline" set "HF_HUB_OFFLINE=1"
set "GRADIO_ANALYTICS_ENABLED=False"
python web\server.py --open
pause
