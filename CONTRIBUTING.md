# 작업 규칙 (사람용)

## 브랜치
- `main`은 항상 실행 가능한 상태. main에 직접 push 금지 → PR로만 병합.
- 브랜치 이름: `담당폴더/작업` (예: `gaze/lens-calib`, `scan/auto-propose`, `web/live-dashboard`, `docs/validation`)
- 브랜치는 1~2시간 안에 끝낼 크기로. 오래 들고 있지 않기.

## 병합 리듬
- 30~60분마다 작은 PR. PR은 다른 1명이 보고 승인(5분 안에). 급하면 채팅에 링크.
- 정각마다 김혜중이 main을 받아 `run_web.bat` / `run_scan.bat` / `run_gaze.bat` 실행 확인.
- 충돌이 나면 자기 브랜치에서 `git pull --rebase origin main` 후 해결. 남의 코드는 지우지 말고 담당자에게 물어보기.

## 시간표 (10/31)
- 03:00 공식 중간점검 전: 각 모듈 단독 실행 + 샘플 계약 파일로 연결 확인
- 07:00 기능 동결: 이후 버그 수정만
- 08:30 발표용 태그 `demo-final` + 시연 녹화 백업
- 09:30 제출

## 공유 계약 변경
- `contracts/` 변경은 팀 채팅에 먼저 올리고 합의 후 김혜중이 반영.

## 절대 올리면 안 되는 것
- 아크릴 제공 엑셀과 그 내용을 복사한 파일, 모델 가중치, 가상환경, 사람 얼굴 사진·영상, API 키
- 저장소는 반드시 Private (대회 규정: 공개 저장소·외부 서비스에 원본 데이터 업로드 금지)

## 처음 받는 법
```
git clone https://github.com/phenom0311/heavy_is_the_chovy.git
cd heavy_is_the_chovy
setup.bat
```
L2CS 가중치 `L2CSNet_gaze360.pkl`은 각자 `models/`에 수동으로 넣기 (README 참고).
