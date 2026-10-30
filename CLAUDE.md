# 팀 공통 규칙 (모든 AI 코딩 에이전트 필독)

이 파일은 AGENTS.md와 CLAUDE.md에 같은 내용으로 들어 있다. 둘 중 하나만 고치지 말고 함께 고친다.

## 0. 시작할 때
- 작업 전 반드시 `git pull --rebase origin main`
- 사용자에게 "누구의 에이전트인지(담당 폴더)"를 확인하고 시작한다. 담당 폴더 밖 파일은 읽기만 한다.

## 1. 담당 폴더
| 담당자 | 깃허브 | 역할 | 수정 가능한 폴더 |
|---|---|---|---|
| 박정민 | @J0MinPark | 공간 스캔 | `booth_vision/scan/` |
| 김혜중 | @jkzk1397 | 시선 추적 + 공용·계약 관리 | `booth_vision/gaze/`, `booth_vision/common/`, `contracts/`, `booth_vision/requirements.txt` |
| 주현상 | @phenom0311 | 웹·대시보드 | `web_demo/`, `dashboard/` |
| 정재서 | @jjaeseo | 발표·데이터 분석·검증 | `docs/`, `analysis/` |
- 담당 밖 파일 수정이 필요하면 수정하지 말고, 필요한 변경을 "요청 사항"으로 출력하고 멈춘다.
- 루트 파일(setup.bat, run_*.bat, env.bat, README.md, AGENTS.md, CLAUDE.md, CONTRIBUTING.md)은 김혜중 담당. 다른 사람은 요청만.

## 2. 공유 계약 (`contracts/`)
- `booth_layout.json`, `live_state.json`, `events.jsonl`의 형식은 `contracts/README.md`가 기준이다.
- 키 이름, 단위, 좌표계를 바꾸지 않는다. 바꿔야 하면 변경안을 출력하고 멈춘다.
- 좌표계: 원점 = 정면 카메라 렌즈, X = 방문객의 오른쪽(+), Y = 위(+), D = 방문객 쪽 거리(+), 단위 cm.
- 다른 모듈이 아직 없으면 `contracts/samples/`의 샘플 파일로 개발한다. (예: 대시보드는 live_state 샘플로 화면 개발)

## 3. 금지
- `git reset --hard`, `git checkout .`, `git clean`, `git push --force`, 다른 사람 브랜치 삭제 금지.
- 파일 전체 재포맷, 요청받지 않은 리팩터링·파일 이동·이름 변경 금지. 요청받은 부분만 최소로 수정.
- 새 패키지 설치 금지. 필요하면 패키지 이름과 이유만 출력하고 멈춘다(requirements.txt는 김혜중만 수정).
- 커밋 금지: `models/`, `.venv/`, `.cache/`, `booth_vision/runtime/`, `*.xlsx`, `data/`, `.env`, 사람 얼굴이 담긴 사진·영상, API 키.
- 아크릴 제공 엑셀을 읽어 그 내용(행, 메모 원문, 개별 값)을 코드·주석·로그·문서에 붙여넣지 않는다. 집계 수치만 허용.

## 4. 코드 규칙
- 파이썬 3.11. 경로는 `pathlib`. 모델·캐시 경로는 `env.bat`의 환경변수(HF_HOME, TORCH_HOME)를 따른다.
- 공용 계산은 `booth_vision/common/geometry.py`(좌표·판정), `gaze_calib.py`(배치도 기준 시선 보정)를 import해서 쓴다. 복사해서 따로 만들지 않는다.
- 새 기능은 기존 동작을 깨지 않게 옵션(인자, 체크박스)으로 추가한다.
- 실행 방법이 바뀌면 그 폴더의 README에 한 줄 추가한다.

## 5. 커밋
- 작은 단위로. 메시지 앞에 `[폴더]` 접두사. 예: `[gaze] 렌즈 보정 키 추가`
- 커밋 전: `python -m py_compile <수정한 파일>`. `common/`을 건드렸다면 `booth_vision/common/`에서 `python test_geometry.py`, `python test_gaze_calib.py` 통과 확인.
- 통합 테스트 절차는 `TESTING.md`.
