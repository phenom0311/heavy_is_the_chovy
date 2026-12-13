@echo off
chcp 65001 >nul
call "%~dp0env.bat"
echo [1/4] 가상환경 만들기 (.venv)
if not exist "%ROOT%.venv" (
  py -3.11 -m venv "%ROOT%.venv" 2>nul || python -m venv "%ROOT%.venv"
)
call "%ROOT%.venv\Scripts\activate.bat"
python -m pip install --upgrade pip
echo [2/4] PyTorch 설치 (NVIDIA GPU가 있으면 CUDA 버전)
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 || pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
) else (
  pip install torch torchvision
)
echo [3/4] 나머지 패키지 설치
pip install -r "%ROOT%booth_vision\requirements.txt"
echo [4/4] 모델 내려받기 (models 폴더 안으로)
python "%ROOT%download_models.py"
echo.
echo 완료. run_scan.bat(공간 스캔) / run_gaze.bat(시선 추적) / run_web.bat(웹 데모)
pause
