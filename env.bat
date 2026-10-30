@echo off
rem 모든 캐시·모델·가상환경을 이 폴더 안에 둡니다. 폴더를 지우면 전부 사라집니다.
set "ROOT=%~dp0"
set "HF_HOME=%ROOT%models\hf"
set "TORCH_HOME=%ROOT%models\torch"
set "PIP_CACHE_DIR=%ROOT%.cache\pip"
set "XDG_CACHE_HOME=%ROOT%.cache"
set "GRADIO_TEMP_DIR=%ROOT%.cache\gradio"
set "MPLCONFIGDIR=%ROOT%.cache\matplotlib"
set "PYTHONUTF8=1"
if exist "%ROOT%.venv\Scripts\activate.bat" call "%ROOT%.venv\Scripts\activate.bat"
