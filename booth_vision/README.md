# 부스 비전 모듈 (공간 스캔 + 다인원 시선 추출)

```
① scan/space_scan_app.py   부스 전체 사진 1장 → 3D 복원(MoGe-2) → 영역 자동 제안/클릭 수정(SAM 2.1) → booth_layout.json
② gaze/gaze_tracker.py     정면 카메라 → 여러 명 얼굴 검출 + 보정 없는 시선 추정(L2CS-Net, Gaze360 학습)
                      → 배치도 위 제품 판정 → events.jsonl / live_state.json / summary.json
common/geometry.py    두 모듈이 공유하는 좌표계(정면 카메라 원점, cm)와 시선-제품 판정
common/test_geometry.py합성 장면 검증 (python test_geometry.py → "모든 검사 통과")
```

## 설치 (팀원 노트북, 파이썬 3.10~3.12)
```bash
pip install torch torchvision          # NVIDIA GPU면 pytorch.org의 CUDA 설치 명령 사용
pip install -r requirements.txt
```
L2CS 가중치: L2CS-Net 깃허브 README의 Google Drive 링크에서 `L2CSNet_gaze360.pkl`을 받아 `models/` 폴더에 넣기.
MoGe-2·SAM 2.1 가중치는 처음 실행할 때 Hugging Face에서 자동으로 받습니다(인터넷 필요).

## ① 공간 스캔
```bash
run_scan.bat                  # http://127.0.0.1:7860
```
1. 부스 전체가 보이게(정면 카메라와 바닥 일부 포함) 2~4m 떨어져서 찍은 사진을 넣고 **사진 분석**
2. 클릭 모드 "정면 카메라 위치" → 사진 속 정면 카메라(노트북 웹캠) 클릭 = 원점
3. **자동 영역 제안**: 패널·모니터(세로면), 테이블(가로면) 후보를 자동으로 나눔
   또는 "물체 +점/−점"으로 클릭 → 이름 입력 → **물체 확정**
4. 표에서 이름을 제품명으로 바꾸고, 좌표(cm)를 고치면 3D 위치가 수정됨. 이름을 비우면 삭제 → **표 수정 반영**
5. **배치 저장** → `booth_layout.json`을 ② 폴더로 복사

CPU만 있으면 기본으로 가벼운 모델(MoGe-2 vitb)을 씁니다. 분석에 수십 초 걸릴 수 있습니다(설치 시 1회).
더 가볍게: `MOGE_ID=Ruicheng/moge-2-vits-normal python space_scan_app.py`

## ② 시선 추출
```bash
run_gaze.bat
```
- 보정 없이 바로 동작 (L2CS는 사람별 보정 없이 시선 각도를 추정)
- 선택 보정: 1m에 서서 `d`(거리), 렌즈를 보며 `c`(시선 치우침). `x`/`y`는 좌우/상하 반전
- 화면: 사람마다 박스·시선 화살표·"#3 NADIA-ANE 4.2s 120cm", 오른쪽 위 미니 배치도(위치·시선·제품별 주목 크기), 응시 알림
- 파일(booth_vision/runtime/): `events.jsonl`(응시 시작·끝·알림), `live_state.json`(0.5초마다 현재 상태), `summary.json`(제품별 총 응시, 함께 본 제품 쌍)

속도: GPU에서는 여러 명도 실시간, CPU에서는 초당 수 프레임일 수 있습니다. 느리면 `--width 960 --height 540`.

## 좌표계
원점 = 정면 카메라 렌즈. X = 방문객이 카메라를 마주 볼 때 방문객의 오른쪽(+), Y = 위(+), D = 방문객 쪽 거리(+). 단위 cm.

## 정직한 한계
- 단일 사진 3D 복원은 수 cm~수십 cm 오차가 있을 수 있음 → 표에서 줄자 측정값으로 고칠 수 있게 함
- 시선은 1~2m에서 패널 단위 구분이 현실적. 제품 간격을 20° 이상, 좌우로 펼친 배치가 유리
- 얼굴 박스 크기로 거리를 추정하므로 사람마다 오차가 있음 → `d` 보정 1회 권장
