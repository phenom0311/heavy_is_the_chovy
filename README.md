# heavy_is_the_chovy — 부스 비전 데모

규칙: [AGENTS.md](AGENTS.md)(AI용) · [CONTRIBUTING.md](CONTRIBUTING.md)(사람용) · 데이터 형식: [contracts/](contracts/README.md) · 통합 테스트: [TESTING.md](TESTING.md)

## 폴더 구조
```
heavy_is_the_chovy
├─ setup.bat            처음 1번: 가상환경·패키지·모델 설치 (전부 이 폴더 안)
├─ run_scan.bat         ① 공간 스캔 (http://127.0.0.1:7860)
├─ run_gaze.bat         ② 정면 카메라 다인원 시선 추적
├─ run_web.bat          브라우저 데모 (http://localhost:8000)
├─ env.bat              캐시 경로를 이 폴더로 고정 (HF_HOME, TORCH_HOME, PIP_CACHE_DIR)
├─ download_models.py   모델 내려받기 → models\
├─ booth_vision\        common(좌표·판정) / scan(공간 스캔) / gaze(시선 추적) / runtime(결과, 깃 제외)
├─ contracts\           모듈 간 데이터 형식 + 샘플
├─ dashboard\ docs\ analysis\   웹 대시보드 / 발표·검증 / 데이터 분석
├─ web_demo\            브라우저 데모 + MediaPipe 엔진
├─ models\              ← 모든 모델 가중치 (지워도 setup.bat으로 다시 받음)
├─ .venv\               ← 가상환경
└─ .cache\              ← pip·gradio 캐시
```

## 처음 할 일
1. `setup.bat` 더블클릭 (10~20분, 인터넷 필요)
2. L2CS 가중치 `L2CSNet_gaze360.pkl`을 L2CS-Net 깃허브 README의 Google Drive 링크에서 받아 `models\`에 넣기
3. `run_scan.bat` → 부스 사진으로 배치도 저장 → `booth_vision\booth_layout.json` (없으면 `contracts\samples\booth_layout.sample.json`을 복사해서 사용)
4. `run_gaze.bat` → 시선 추적

## 정리(삭제)
`models`, `.venv`, `.cache` 폴더를 지우면 용량이 모두 정리됩니다. 폴더 전체를 지워도 시스템에 남는 것은 파이썬 본체뿐입니다.
