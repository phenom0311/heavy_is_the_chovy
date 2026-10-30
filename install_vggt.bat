@echo off
chcp 65001 >nul
call "%~dp0env.bat"
echo [1/3] VGGT 코드 설치 (numpy 버전을 바꾸지 않도록 --no-deps)
pip install --no-deps git+https://github.com/facebookresearch/vggt.git
echo [2/3] 필요한 작은 패키지
pip install einops safetensors
echo [3/3] VGGT-1B 모델 다운로드 (약 5GB, models\hf 안에 저장)
python -c "from huggingface_hub import snapshot_download; p=snapshot_download('facebook/VGGT-1B', allow_patterns=['config.json','model.safetensors']); print('VGGT 모델 위치:', p)"
pause
