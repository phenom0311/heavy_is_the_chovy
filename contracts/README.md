# 공유 데이터 계약

## 좌표계 (모든 모듈 공통)
원점 = 정면 카메라 렌즈. 방문객이 카메라를 마주 보고 선 상태 기준.
- X: 방문객의 오른쪽 +, 왼쪽 −
- Y: 렌즈보다 위 +, 아래 −
- D: 카메라에서 방문객 쪽으로의 거리 +, 카메라 면보다 뒤 −
- 단위 cm, 각도는 도(°). yaw +: 방문객의 오른쪽을 봄, pitch +: 위를 봄

## 1. booth_layout.json — 공간 스캔(scan) → 시선 추적(gaze)
위치: `booth_vision/booth_layout.json` (깃 제외). 샘플: `samples/booth_layout.sample.json`
```
{"units":"cm","objects":[{"name":"GPUBASE","kind":"세로면(패널·모니터·포스터)","x":-90,"y":15,"d":0,"w":50,"h":70,"depth":5}]}
```
- name: 제품·영역 이름 (아크릴 제품명 권장)
- x,y,d: 대표점, w,h: 폭·높이, depth: 두께(선택), kind: 선택
- **카메라 항목**: name이 `CAM`으로 시작하면(CAM0, CAM1, CAM2) 판정 대상이 아니라 카메라 위치로 쓴다. 선택 필드 yaw, pitch(도; yaw + = 렌즈가 X+ 쪽, pitch + = 렌즈가 위). 없으면 방문객 위치(기본 0,35,130)를 향한다고 가정. CAM0은 원점(노트북)이라 생략 가능.
```
{"name":"CAM1","x":0,"y":45,"d":0}, {"name":"CAM1","x":60,"y":0,"d":0,"yaw":-30,"pitch":0}
```

## 2. live_state.json — 시선 추적(gaze) → 대시보드(web)
위치: `booth_vision/runtime/live_state.json`, 0.5초마다 덮어씀. 샘플: `samples/live_state.sample.json`
- people[]: id, pos_cm[X,Y,D], yaw, pitch, looking_at(제품명|null), dwell{제품명: 초}, best_cam(다중 카메라일 때만: 이 사람 시선에 가장 많이 반영된 카메라)
- cams[]: 다중 카메라일 때만, 사용 중인 카메라 이름
- totals{제품명: 초}: 실행 이후 누적 응시
- pairs[]: {a,b,n} 같은 사람이 이어서 본 제품 쌍 횟수

## 3. events.jsonl — 시선 추적(gaze) → 분석(analysis)
위치: `booth_vision/runtime/events.jsonl`, 한 줄에 이벤트 하나. 샘플: `samples/events.sample.jsonl`
- event: "start" | "end" | "alert"
- start: t, person, object, pos_cm / end: t, person, object, sec / alert: t, person, object

## 4. runtime/scene/ — 공간 스캔(scan) → 시선 뷰어(viewer)·대시보드(web)
'배치 저장'을 누르면 같이 생김. 위치: `booth_vision/runtime/scene/` (깃 제외)
- points.npz: `v`(N,3) 부스 좌표 cm(float16), `rgb`(N,3) uint8 — 3D 점지도
- zones.json: `{"zones":[{"name","image":"zone_0.jpg","color":[r,g,b]}], "overview":"scene_full.jpg"}` — 구역별 사진(카드 표시용)
- 대시보드에서 "지금 보는 구역" 카드를 만들 때 live_state.json의 looking_at → zones.json의 image를 쓰면 됨
