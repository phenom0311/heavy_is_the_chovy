"""② 정면 카메라 다인원 시선 추출 → 부스 배치도(booth_layout.json)의 어느 제품을 보는지 실시간 판정

사용 모델
  - L2CS-Net (Gaze360 학습): 보정 없이(calibration-free) 사람마다 시선 각도 추정. 고개를 크게 돌리거나 멀리 있어도 동작하도록 학습됨
  - RetinaFace (L2CS 파이프라인 내장): 여러 얼굴 검출
보정은 선택 사항: 'd'=1m 거리 보정, 'c'=렌즈 기준 보정(선택). 보정 없이도 바로 동작.

실행: python gaze_tracker.py --layout booth_layout.json --weights models/L2CSNet_gaze360.pkl
키: q 종료 · r 통계 초기화 · d 거리 보정(1m에 서서) · c 렌즈 보정(렌즈 바라보기) · x/y 좌우/상하 반전
출력: events.jsonl(응시 시작/종료), live_state.json(0.5초마다 현재 상태), summary.json(종료 시)
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from geometry import ray_from_angles, angles_of, hit_test, load_layout
BV = Path(__file__).resolve().parents[1]
OUT = BV / "runtime"; OUT.mkdir(exist_ok=True)   # events.jsonl, live_state.json, summary.json

ap = argparse.ArgumentParser()
ap.add_argument("--layout", default=str(BV / "booth_layout.json"))
ap.add_argument("--weights", default=str(BV.parent / "models" / "L2CSNet_gaze360.pkl"))
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--hfov", type=float, default=70.0, help="카메라 가로 화각(도). 노트북 웹캠 대략 65~78")
ap.add_argument("--face-cm", type=float, default=16.0, help="얼굴 박스 실제 폭 가정(cm). 'd' 보정으로 자동 조정")
ap.add_argument("--tol", type=float, default=12.0, help="판정 허용각(도, 물체 가장자리 기준)")
ap.add_argument("--alert", type=float, default=6.0, help="한 제품 연속 응시 알림 기준(초)")
ap.add_argument("--min-face", type=int, default=40, help="이보다 작은 얼굴(px)은 무시")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

from l2cs import Pipeline  # pip install git+https://github.com/edavalosanaya/L2CS-Net.git@main

pipe = Pipeline(weights=Path(args.weights), arch="ResNet50", device=torch.device(args.device))
objects = load_layout(args.layout) if Path(args.layout).exists() else [
    {"name": "GPUBASE", "x": -90, "y": 15, "d": 0, "w": 50, "h": 70},
    {"name": "AgentBase", "x": -35, "y": 15, "d": 0, "w": 40, "h": 60},
    {"name": "ModelBase", "x": 35, "y": 15, "d": 0, "w": 40, "h": 60},
    {"name": "NADIA-ANE", "x": 90, "y": 15, "d": 0, "w": 50, "h": 70}]
COL = [(255, 166, 88), (80, 185, 63), (186, 120, 247), (34, 153, 210), (247, 113, 163), (207, 197, 57), (114, 123, 255), (65, 179, 227)]
for i, o in enumerate(objects):
    o["color"] = COL[i % len(COL)]

cap = cv2.VideoCapture(args.cam)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fx = (W / 2) / math.tan(math.radians(args.hfov / 2))
face_cm = args.face_cm
yaw_bias = pitch_bias = 0.0
flip_x = flip_y = False

# ---------------------------------------------------------------- 추적
class Track:
    nid = 1
    def __init__(self, box, now):
        self.id = Track.nid; Track.nid += 1
        self.box, self.first, self.last = box, now, now
        self.cur, self.cur_since = None, now
        self.dwell, self.alerted, self.seq = {}, set(), []
        self.yaw = self.pitch = None
tracks: list[Track] = []

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

def assign(boxes, now):
    global tracks
    out, used = [None] * len(boxes), set()
    for t in tracks:
        best, bi = 0.2, -1
        for i, b in enumerate(boxes):
            if i in used: continue
            s = iou(t.box, b)
            if s > best: best, bi = s, i
        if bi >= 0:
            used.add(bi); t.box, t.last = boxes[bi], now; out[bi] = t
    for i, b in enumerate(boxes):
        if out[i] is None:
            t = Track(b, now); tracks.append(t); out[i] = t
    tracks = [t for t in tracks if now - t.last < 1.5]
    return out

# ---------------------------------------------------------------- 기하
def head_position(b):
    """얼굴 박스 → 정면 카메라 기준 머리 위치 V(cm)."""
    bw = max(b[2] - b[0], 1)
    dist = fx * face_cm / bw
    cx, cy = (b[0] + b[2]) / 2 - W / 2, (b[1] + b[3]) / 2 - H / 2
    X_cam, Y_cam = cx * dist / fx, cy * dist / fx
    sx = 1 if flip_x else -1      # 영상 오른쪽 = 방문객의 왼쪽
    sy = 1 if flip_y else -1      # 영상 아래 = 아래
    return np.array([sx * X_cam, sy * Y_cam, dist])

def gaze_angles(p0, p1):
    """L2CS 출력 → V 좌표 yaw/pitch(도). L2CS 그리기 규약: 화면상 dx = -sin(p0)cos(p1), dy = -sin(p1)."""
    dx, dy = -math.sin(p0) * math.cos(p1), -math.sin(p1)
    dz = -math.cos(p0) * math.cos(p1)                            # 카메라 쪽(거리 감소)
    sx = 1 if flip_x else -1; sy = 1 if flip_y else -1
    return angles_of(np.array([sx * dx, sy * dy, dz]))

# ---------------------------------------------------------------- 기록
events = open(OUT / "events.jsonl", "a", encoding="utf-8")
def log(ev): events.write(json.dumps(ev, ensure_ascii=False) + "\n"); events.flush()
totals = {o["name"]: 0.0 for o in objects}
pairs = {}
alerts = []
calib = None   # ("d"|"c", until, samples)
last_state = 0
fps_t, fps_n, fps = time.time(), 0, 0
prev = time.time()

def minimap(img, people):
    """오른쪽 위: 위에서 본 배치도 + 사람 위치 + 시선."""
    mw, mh = 360, 300; x0, y0 = W - mw - 10, 10
    over = img.copy(); cv2.rectangle(over, (x0, y0), (x0 + mw, y0 + mh), (20, 17, 13), -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    tx = lambda x: int(x0 + mw / 2 + x / 200 * (mw / 2 - 15)); tz = lambda d: int(y0 + mh - 20 - d / 300 * (mh - 40))
    cv2.circle(img, (tx(0), tz(0)), 6, (255, 255, 255), -1)
    tot = sum(totals.values()) or 1
    for o in objects:
        r = int(8 + 30 * totals[o["name"]] / tot)
        cv2.circle(img, (tx(o["x"]), tz(o["d"])), r, o["color"], 2)
        cv2.putText(img, o["name"][:10], (tx(o["x"]) - 30, tz(o["d"]) - r - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, o["color"], 1)
    for t, hv, ray, hit in people:
        c = hit["color"] if hit else (160, 160, 160)
        L = hv[2] + 40
        cv2.line(img, (tx(hv[0]), tz(hv[2])), (tx(hv[0] + ray[0] * L), tz(hv[2] + ray[2] * L)), c, 2)
        cv2.circle(img, (tx(hv[0]), tz(hv[2])), 7, c, -1)
        cv2.putText(img, f"#{t.id}", (tx(hv[0]) + 8, tz(hv[2])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

print("시작: q 종료, d 거리보정, c 렌즈보정, x/y 반전, r 초기화")
while True:
    ok, frame = cap.read()
    if not ok: break
    now = time.time(); dt = min(now - prev, 0.3); prev = now
    try:
        res = pipe.step(frame)
        boxes = [tuple(map(float, b)) for b in res.bboxes]
        p0s, p1s = np.asarray(res.pitch).ravel(), np.asarray(res.yaw).ravel()
    except Exception:
        boxes, p0s, p1s = [], [], []     # 얼굴이 없으면 L2CS가 예외를 낼 수 있음
    keep = [i for i, b in enumerate(boxes) if b[2] - b[0] >= args.min_face]
    boxes = [boxes[i] for i in keep]; p0s = [p0s[i] for i in keep]; p1s = [p1s[i] for i in keep]
    trs = assign(boxes, now)
    people = []
    for t, b, p0, p1 in zip(trs, boxes, p0s, p1s):
        hv = head_position(b)
        yaw, pitch = gaze_angles(p0, p1)
        t.yaw = yaw if t.yaw is None else 0.6 * t.yaw + 0.4 * yaw          # 흔들림 감소
        t.pitch = pitch if t.pitch is None else 0.6 * t.pitch + 0.4 * pitch
        Y, P = t.yaw + yaw_bias, t.pitch + pitch_bias
        ray = ray_from_angles(Y, P)
        hit, ang = hit_test(hv, ray, objects, args.tol)
        name = hit["name"] if hit else None
        if name:
            t.dwell[name] = t.dwell.get(name, 0) + dt; totals[name] += dt
        if name != t.cur:
            if t.cur: log({"t": now, "person": t.id, "event": "end", "object": t.cur, "sec": round(now - t.cur_since, 2)})
            if name:
                log({"t": now, "person": t.id, "event": "start", "object": name, "pos_cm": [round(v) for v in hv]})
                if t.seq and t.seq[-1] != name:
                    k = tuple(sorted((t.seq[-1], name))); pairs[k] = pairs.get(k, 0) + 1   # 함께 본 제품 쌍
                t.seq.append(name)
            t.cur, t.cur_since = name, now
        if name and now - t.cur_since >= args.alert and name not in t.alerted:
            t.alerted.add(name); alerts.insert(0, f"#{t.id}가 {name}을(를) {now - t.cur_since:.0f}초째 보는 중 -> 다가가세요")
            log({"t": now, "person": t.id, "event": "alert", "object": name}); alerts[:] = alerts[:4]
        people.append((t, hv, ray, hit))
        # 보정 샘플 (가장 큰 얼굴)
        if calib and b == max(boxes, key=lambda q: q[2] - q[0]):
            calib[2].append((b[2] - b[0], *(np.array(angles_of(-hv)) - np.array([t.yaw, t.pitch]))))
        # 그리기
        c = hit["color"] if hit else (160, 160, 160)
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        ccx, ccy = (x1 + x2) // 2, (y1 + y2) // 2
        L = (x2 - x1) * 1.6
        dx, dy = -math.sin(p0) * math.cos(p1), -math.sin(p1)
        cv2.arrowedLine(frame, (ccx, ccy), (int(ccx + dx * L), int(ccy + dy * L)), c, 3, tipLength=0.2)
        label = f"#{t.id} {name or '-'} {now - t.cur_since:.1f}s  {hv[2]:.0f}cm"
        cv2.rectangle(frame, (x1, y1 - 26), (x1 + 11 * len(label), y1), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    # 보정 처리
    if calib:
        kind, until, s = calib
        cv2.putText(frame, "1m에 서서 정면 보기" if kind == "d" else "카메라 렌즈 보기", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        if now > until:
            calib = None
            if len(s) > 5:
                s = np.array(s)
                if kind == "d":
                    face_cm = face_cm * 100.0 / (fx * face_cm / np.median(s[:, 0]))
                    print(f"거리 보정 완료: 얼굴폭 가정 {face_cm:.1f}cm")
                else:
                    yaw_bias, pitch_bias = float(np.median(s[:, 1])), float(np.median(s[:, 2]))
                    print(f"렌즈 보정 완료: yaw {yaw_bias:.1f}°, pitch {pitch_bias:.1f}°")
    minimap(frame, people)
    for i, a in enumerate(alerts):
        cv2.putText(frame, a, (20, 40 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    fps_n += 1
    if now - fps_t > 1: fps, fps_n, fps_t = fps_n, 0, now
    cv2.putText(frame, f"{fps} fps  people {len(people)}  device {args.device}", (20, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if now - last_state > 0.5:
        last_state = now
        with open(OUT / "live_state.json", "w", encoding="utf-8") as f:
            json.dump({"t": now, "people": [{"id": t.id, "pos_cm": [round(v) for v in hv], "yaw": round(t.yaw, 1), "pitch": round(t.pitch, 1),
                                              "looking_at": t.cur, "dwell": {k: round(v, 1) for k, v in t.dwell.items()}}
                                             for t, hv, _, _ in people],
                       "totals": {k: round(v, 1) for k, v in totals.items()},
                       "pairs": [{"a": a, "b": b, "n": n} for (a, b), n in pairs.items()]}, f, ensure_ascii=False)
    cv2.imshow("gaze_tracker", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"): break
    if k == ord("r"): totals = {o["name"]: 0.0 for o in objects}; pairs = {}; tracks.clear()
    if k == ord("d"): calib = ("d", now + 2.0, [])
    if k == ord("c"): calib = ("c", now + 2.0, [])
    if k == ord("x"): flip_x = not flip_x
    if k == ord("y"): flip_y = not flip_y

with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump({"totals_sec": {k: round(v, 1) for k, v in totals.items()},
               "co_viewed_pairs": [{"a": a, "b": b, "n": n} for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])]},
              f, ensure_ascii=False, indent=2)
cap.release(); cv2.destroyAllWindows()
