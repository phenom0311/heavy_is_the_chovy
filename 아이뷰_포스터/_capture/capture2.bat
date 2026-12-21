@echo off
cd /d "%~dp0..\.."
call env.bat
python "%~dp0capture2.py"
