"""②-다중 카메라: 카메라 2대(예: 노트북 + 1m 웹캠)를 합쳐 시선 판정 정확도, 특히 위/아래를 올린다.

왜 더 정확해지나
  - 시선 모델(L2CS)은 얼굴이 카메라를 정면으로 볼 때 가장 정확하고, 옆·위·아래로 돌아갈수록 오차가 커진다.
  - 카메라 하나를 노트북 바로 위(+45cm)에 두면, 위쪽을 볼 때는 위 카메라가, 아래쪽을 볼 때는 노트북이 정면이 된다.
  - 사람마다 '가장 정면으로 보이는 카메라'의 추정을 크게 반영해 하나의 시선으로 합친다(common/multiview.py: fuse).
  - 시뮬레이션(test_multiview.py): 기둥4×상하 8영역 판정 1대 66% → 2대 82%, 위/아래만 72% → 86%.

카메라 위치
  - 배치도(booth_layout.json)에 이름이 CAM0/CAM1/CAM2인 항목으로 둔다. 공간 스캔에서 웹캠을 물체처럼 클릭하고 이름만 CAM1로 바꾸면 된다.
  - CAM0 = 노트북(원점). CAM1/CAM2의 방향(yaw/pitch)은 안 적으면 '방문객이 서는 곳(--aim)'을 향한다고 가정.
  - 배치도에 없으면 --pose "CAM1:0,45,0" 처럼 노트북 렌즈 기준으로 줄자로 잰 값(cm)을 넣는다(기본값이 이것).

실행: python multi_cam_tracker.py --cams 0,1      (비교용 1대: --cams 0)
키: q 종료 · r 초기화 · d 거리 보정(CAM0에서 1m) · k 배치도 보정(카메라별로 따로 맞춤)
    1~9 대상 선택 → v 5초 검증 · a 전체 자동 시험(모든 영역을 차례로 4초씩, 끝나면 일치율·위아래·FPS 요약)
출력: gaze_tracker.py와 같은 runtime/live_state.json, events.jsonl, validation.csv (+ 사람마다 best_cam)
"""
from __future__ import annotations
import argparse, json, math, sys, threading, time
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from geometry import angles_of, hit_test, load_layout
from gaze_calib import fit_mapping, apply_mapping, angle_between
from multiview import Cam, cams_from_layout, aim_angles, fuse
BV = Path(__file__).resolve().parents[1]
OUT = BV / "runtime"; OUT.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--cams", default="0,1", help="카메라 번호(OpenCV). 순서대로 CAM0, CAM1. 1대 비교는 --cams 0")
ap.add_argument("--pose", default="", help='배치도에 CAM이 없을 때: "CAM1:x,y,d[,yaw,pitch];CAM2:..." (cm, 도)')
ap.add_argument("--aim", default="0,35,130", help="웹캠이 향하는 방문객 위치 x,y,d (cm)")
ap.add_argument("--layout", default=str(BV / "booth_layout.json"))
ap.add_argument("--weights", default=str(BV.parent / "models" / "L2CSNet_gaze360.pkl"))
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--height", type=int, default=540)
ap.add_argument("--hfov", default="70", help="카메라별 가로 화각. 하나면 공통, 아니면 '70,78,78'")
ap.add_argument("--face-cm", type=float, default=16.0)
ap.add_argument("--tol", type=float, default=10.0)
ap.add_argument("--alert", type=float, default=6.0)
ap.add_argument("--min-face", type=int, default=36)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

from l2cs import Pipeline
pipe = Pipeline(weights=Path(args.weights), arch="ResNet50", device=torch.device(args.device))

# ---------------------------------------------------------------- 배치도 + 카메라
raw = load_layout(args.layout) if Path(args.layout).exists() else [
    {"name": f"기둥{i+1}{'상하'[j]}", "x": x, "y": y, "d": 0, "w": 40, "h": 40}
    for i, x in enumerate([-120, -40, 40, 120]) for j, y in enumerate([55, -25])]
aim = tuple(float(v) for v in args.aim.split(","))
for part in filter(None, args.pose.split(";")):
    nm, vals = part.split(":"); v = [float(t) for t in vals.split(",")]
    raw = [o for o in raw if o["name"].upper() != nm.upper()]
    o = {"name": nm.upper(), "x": v[0], "y": v[1], "d": v[2]}
    if len(v) >= 5: o["yaw"], o["pitch"] = v[3], v[4]
    raw.append(o)
cams, objects = cams_from_layout(raw, aim)
ids = [int(c) for c in args.cams.split(",")]
if len(cams) < len(ids):          # 배치도에 위치가 없으면 기본값: 좌상·우하 (참고 사진1 같은 기둥 부스용)
    defaults = [("CAM1", 0, 45, 0), ("CAM2", 0, -30, 0)]   # 노트북 바로 위 / (있다면) 바로 아래
    for nm, x, y, d in defaults[len(cams) - 1:len(ids) - 1]:
        cams.append(Cam(nm, x, y, d, *aim_angles((x, y, d), aim)))
        print(f"[경고] {nm} 위치가 배치도에 없어 기본값 ({x},{y},{d})cm 사용 → --pose로 실제 값 넣기")
cams = cams[:len(ids)]
hfovs = [float(h) for h in args.hfov.split(",")]; hfovs += [hfovs[-1]] * (len(ids) - len(hfovs))
for c in cams:
    print(f"{c.name}: 위치 ({c.P[0]:.0f},{c.P[1]:.0f},{c.P[2]:.0f})cm, 방향 yaw {c.yaw:.0f}° pitch {c.pitch:.0f}°")
COL = [(255, 166, 88), (80, 185, 63), (186, 120, 247), (34, 153, 210), (247, 113, 163), (207, 197, 57), (114, 123, 255), (65, 179, 227)]
for i, o in enumerate(objects): o["color"] = COL[i % len(COL)]

# ---------------------------------------------------------------- 카메라 읽기 (카메라마다 스레드, 항상 최신 프레임)
def open_camera(idx, width, height, budget=4.0):
    """윈도우는 카메라마다 잘 되는 방식이 달라서 MSMF → DSHOW 순서로, 실제 프레임이 나오는지까지 확인.
    해상도는 바꾸지 않는다(지원 안 하는 해상도를 요청하면 웹캠이 멈추는 경우가 있음) → 크면 소프트웨어로 줄인다.
    방식마다 최대 budget초만 기다린다."""
    backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("기본", cv2.CAP_ANY)]
    for bname, be in backends:
        print(f"카메라 {idx}: {bname}로 여는 중...", flush=True)
        t0 = time.time()
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened(): cap.release(); continue
        f = None
        while time.time() - t0 < budget:                  # 켜지는 데 시간이 걸리는 웹캠 대비
            ok, f = cap.read()
            if ok and f is not None and f.mean() > 2: break
            f = None; time.sleep(0.05)
        if f is not None:
            print(f"카메라 {idx}: {bname}로 열림, {f.shape[1]}x{f.shape[0]}", flush=True)
            return cap
        print(f"카메라 {idx}: {bname} 실패", flush=True)
        cap.release()
    return None


class Grabber:
    def __init__(self, idx):
        self.cap = open_camera(idx, args.width, args.height)
        self.frame, self.ok = None, self.cap is not None
    def start(self):
        if self.ok: threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok:
                if f.shape[1] > args.width:              # 크면 줄이기(속도)
                    f = cv2.resize(f, (args.width, int(f.shape[0] * args.width / f.shape[1])))
                self.frame = f
            else: time.sleep(0.01)
grabs = [Grabber(i) for i in ids]                         # 모두 연 다음에 읽기 시작(동시에 열면 멈추는 웹캠 대비)
for g in grabs: g.start()
for g, i in zip(grabs, ids):
    if not g.ok: print(f"[오류] 카메라 {i}에서 영상이 안 나옴. find_cameras.bat로 번호 확인, 다른 앱(Zoom·카메라 앱·브라우저 탭)이 쓰고 있으면 끄기")
if not any(g.ok for g in grabs): sys.exit("열린 카메라가 없음")
time.sleep(1.0)

face_cm = args.face_cm
calib_maps = []
for c in cams:
    m = {"gy": 1.0, "by": 0.0, "gp": 1.0, "bp": 0.0}
    p = OUT / f"gaze_calib_{c.name}.json"
    if p.exists(): m.update(json.loads(p.read_text(encoding="utf-8")).get("mapping", {})); print(f"{c.name} 보정 불러옴")
    calib_maps.append(m)

# ---------------------------------------------------------------- 한글 표시
from PIL import Image, ImageDraw, ImageFont
_fc, _q = {}, []
def _font(s):
    if s not in _fc:
        _fc[s] = None
        for f in ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
            try: _fc[s] = ImageFont.truetype(f, s); break
            except Exception: pass
    return _fc[s]
def put_kr(text, org, color=(255, 255, 255), size=20): _q.append((text, org, color, size))
def flush_kr(img):
    if not _q: return
    if _font(20) is None:
        for t, o, c, s in _q: cv2.putText(img, t.encode("ascii", "replace").decode(), o, cv2.FONT_HERSHEY_SIMPLEX, s / 32, c, 2)
    else:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
        for t, o, c, s in _q: d.text((o[0], o[1] - s), t, font=_font(s), fill=c[::-1], stroke_width=2, stroke_fill=(0, 0, 0))
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    _q.clear()

# ---------------------------------------------------------------- 카메라 로컬 기하 (gaze_tracker.py와 같은 규약)
def head_local(b, W, H, fx):
    bw = max(b[2] - b[0], 1); dist = fx * face_cm / bw
    cx, cy = (b[0] + b[2]) / 2 - W / 2, (b[1] + b[3]) / 2 - H / 2
    return np.array([-cx * dist / fx, -cy * dist / fx, dist])
def gaze_local(p0, p1):
    dx, dy, dz = -math.sin(p0) * math.cos(p1), -math.sin(p1), -math.cos(p0) * math.cos(p1)
    return angles_of(np.array([-dx, -dy, dz]))
def local_obj(cam, o):
    p = cam.to_local_point([o["x"], o["y"], o["d"]]); return {**o, "x": p[0], "y": p[1], "d": p[2]}

# ---------------------------------------------------------------- 사람 추적 (부스 좌표 머리 위치로)
class Person:
    nid = 1
    def __init__(self, H, now):
        self.id = Person.nid; Person.nid += 1
        self.H, self.r, self.last = H, None, now
        self.cur, self.cur_since, self.dwell, self.alerted, self.seq = None, now, {}, set(), []
people_tr: list[Person] = []
def track(fused, now):
    global people_tr
    out, used = [], set()
    for f in fused:
        best, bp = 45.0, None
        for p in people_tr:
            if id(p) in used: continue
            dd = np.linalg.norm(p.H - f["H"])
            if dd < best: best, bp = dd, p
        if bp is None: bp = Person(f["H"], now); people_tr.append(bp)
        used.add(id(bp)); bp.H = 0.5 * bp.H + 0.5 * f["H"]; bp.last = now
        bp.r = f["r"] if bp.r is None else (0.6 * bp.r + 0.4 * f["r"]); bp.r /= np.linalg.norm(bp.r)
        out.append((bp, f))
    people_tr = [p for p in people_tr if now - p.last < 1.5]
    return out

events = open(OUT / "events.jsonl", "a", encoding="utf-8")
def log(ev): events.write(json.dumps(ev, ensure_ascii=False) + "\n"); events.flush()
totals = {o["name"]: 0.0 for o in objects}; pairs = {}; alerts = []
seq = val = calib_d = None; val_target = 0; val_rows = []
auto = None       # 전체 자동 시험: {"queue": [...], "next_at": t, "rows": [], "fps": []}
last_state = 0; prev = time.time(); fps_t, fps_n, fps = time.time(), 0, 0

# ---------------------------------------------------------------- 지도: 위에서 본 것(좌우) + 옆에서 본 것(위아래)
def maps(w, h, tracked, off=(0, 0)):
    img = np.full((h, w, 3), (20, 17, 13), np.uint8)
    hw = w // 2
    tx = lambda x: int(hw / 2 + x / 200 * (hw / 2 - 12)); tz = lambda d: int(h - 25 - d / 280 * (h - 50))
    sy = lambda y: int(h / 2 - y / 120 * (h / 2 - 25)); sz = lambda d: int(hw + 20 + d / 280 * (hw - 40))
    put_kr("위에서 본 배치 (좌우)", (off[0] + 8, off[1] + 22), (200, 200, 200), 16)
    put_kr("옆에서 본 배치 (위아래)", (off[0] + hw + 8, off[1] + 22), (200, 200, 200), 16)
    cv2.line(img, (hw, 0), (hw, h), (60, 60, 60), 1)
    tot = sum(totals.values()) or 1
    for o in objects:
        r = int(6 + 22 * totals[o["name"]] / tot)
        cv2.circle(img, (tx(o["x"]), tz(o["d"])), r, o["color"], 2)
        cv2.rectangle(img, (sz(o["d"]) - 4, sy(o["y"] + o.get("h", 30) / 2)), (sz(o["d"]) + 4, sy(o["y"] - o.get("h", 30) / 2)), o["color"], -1)
    for c in cams:
        cv2.drawMarker(img, (tx(c.P[0]), tz(c.P[2])), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
        cv2.drawMarker(img, (sz(c.P[2]), sy(c.P[1])), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
        cv2.putText(img, c.name[-1], (sz(c.P[2]) + 8, sy(c.P[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for p, f, hit in tracked:
        col = hit["color"] if hit else (160, 160, 160); L = p.H[2] + 30
        cv2.line(img, (tx(p.H[0]), tz(p.H[2])), (tx(p.H[0] + p.r[0] * L), tz(p.H[2] + p.r[2] * L)), col, 2)
        cv2.circle(img, (tx(p.H[0]), tz(p.H[2])), 6, col, -1)
        cv2.line(img, (sz(p.H[2]), sy(p.H[1])), (sz(p.H[2] + p.r[2] * L), sy(p.H[1] + p.r[1] * L)), col, 2)
        cv2.circle(img, (sz(p.H[2]), sy(p.H[1])), 6, col, -1)
        cv2.putText(img, f"#{p.id}", (tx(p.H[0]) + 8, tz(p.H[2])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img

TW, TH = 640, 360
print("시작: q 종료, d 거리보정, k 배치도 보정, 1~9 대상 선택 후 v 검증, a 전체 자동 시험, r 초기화")
while True:
    now = time.time(); dt = min(now - prev, 0.3); prev = now
    frames = [g.frame.copy() if g.frame is not None else np.zeros((args.height, args.width, 3), np.uint8) for g in grabs]
    obs, per_cam = [], []
    for ci, (cam, fr) in enumerate(zip(cams, frames)):
        Hh, Ww = fr.shape[:2]; fx = (Ww / 2) / math.tan(math.radians(hfovs[ci] / 2))
        try:
            res = pipe.step(fr)
            boxes = [tuple(map(float, b)) for b in res.bboxes]
            p0s, p1s = np.asarray(res.pitch).ravel(), np.asarray(res.yaw).ravel()
        except Exception:
            boxes, p0s, p1s = [], [], []
        dets = []
        for b, p0, p1 in zip(boxes, p0s, p1s):
            if b[2] - b[0] < args.min_face: continue
            hl = head_local(b, Ww, Hh, fx); yl, pl = gaze_local(p0, p1)
            Y, P = apply_mapping(calib_maps[ci], yl, pl)
            Hb, rb = cam.to_booth(hl, Y, P)
            o = {"cam": ci, "H": Hb, "r": rb, "face_px": (b[2] - b[0]) ** 2, "dist": float(hl[2]),
                 "hl": hl, "raw": (yl, pl), "box": b, "p": (p0, p1)}
            obs.append(o); dets.append(o)
        per_cam.append(dets)
    fused = fuse(obs, cams, link_cm=50)
    tracked = []
    demo = max(fused, key=lambda f: max(m["face_px"] for m in f["members"])) if fused else None
    for p, f in track(fused, now):
        hit, _ = hit_test(p.H, p.r, objects, args.tol)
        name = hit["name"] if hit else None
        if name: p.dwell[name] = p.dwell.get(name, 0) + dt; totals[name] += dt
        if name != p.cur:
            if p.cur: log({"t": now, "person": p.id, "event": "end", "object": p.cur, "sec": round(now - p.cur_since, 2)})
            if name:
                log({"t": now, "person": p.id, "event": "start", "object": name, "pos_cm": [round(v) for v in p.H], "best_cam": cams[f["best_cam"]].name})
                if p.seq and p.seq[-1] != name:
                    k = tuple(sorted((p.seq[-1], name))); pairs[k] = pairs.get(k, 0) + 1
                p.seq.append(name)
            p.cur, p.cur_since = name, now
        if name and now - p.cur_since >= args.alert and name not in p.alerted:
            p.alerted.add(name); alerts.insert(0, f"#{p.id}가 {name}을(를) {now - p.cur_since:.0f}초째 보는 중 -> 다가가세요")
            log({"t": now, "person": p.id, "event": "alert", "object": name}); alerts[:] = alerts[:4]
        p.best = cams[f["best_cam"]].name; p.front = f["front"]
        tracked.append((p, f, hit))
        for m in f["members"]: m["person"], m["hit"] = p, hit
        if f is demo:
            if calib_d is not None:
                c0 = [m for m in f["members"] if m["cam"] == 0]
                if c0: calib_d.append(c0[0]["box"][2] - c0[0]["box"][0])
            if seq and seq["collecting"]:
                for m in f["members"]:      # 카메라마다 '그 카메라 로컬' 정답으로 따로 모음
                    seq["samples"][m["cam"]].append((m["hl"].copy(), *m["raw"], local_obj(cams[m["cam"]], objects[seq["i"]])))
            if val:
                val["n"] += 1; val["hit"] += (name == val["obj"]["name"]); val["dist"].append(float(p.H[2]))
                Yb, Pb = angles_of(p.r); val["errs"].append(angle_between(p.H, Yb, Pb, val["obj"]))
                val["cams"][p.best] = val["cams"].get(p.best, 0) + 1
    # 카메라 화면 그리기
    tiles = []
    for ci, (cam, fr, dets) in enumerate(zip(cams, frames, per_cam)):
        sx, sy_ = TW / fr.shape[1], TH / fr.shape[0]
        t = cv2.resize(fr, (TW, TH))
        for m in dets:
            p = m.get("person"); hit = m.get("hit")
            col = hit["color"] if hit else (160, 160, 160)
            x1, y1, x2, y2 = int(m["box"][0] * sx), int(m["box"][1] * sy_), int(m["box"][2] * sx), int(m["box"][3] * sy_)
            best = p is not None and p.best == cam.name
            cv2.rectangle(t, (x1, y1), (x2, y2), col, 4 if best else 1)
            p0, p1 = m["p"]; L = (x2 - x1) * 1.5; cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.arrowedLine(t, (cx, cy), (int(cx - math.sin(p0) * math.cos(p1) * L), int(cy - math.sin(p1) * L)), col, 2, tipLength=0.2)
            if p is not None:
                put_kr(f"#{p.id} 정면도 {p.front.get(cam.name, 0):.2f}" + (" ★" if best else ""), (x1 + (ci % 2) * TW, y1 - 6 + (ci // 2) * TH), col, 16)
        put_kr(f"{cam.name}  ({cam.P[0]:.0f},{cam.P[1]:.0f})cm   ★=이 사람 시선에 가장 많이 반영", ((ci % 2) * TW + 8, (ci // 2) * TH + 24), (255, 255, 255), 16)
        tiles.append(t)
    if len(tiles) == 1: tiles.append(np.zeros((TH, TW, 3), np.uint8))
    if len(tiles) <= 2:   # 2대: 위 줄 카메라 2개, 아래 줄 지도(가로로 넓게)
        canvas = np.vstack([np.hstack(tiles[0:2]), maps(2 * TW, TH, tracked, (0, TH))])
    else:
        canvas = np.vstack([np.hstack(tiles[0:2]), np.hstack([tiles[2], maps(TW, TH, tracked, (TW, TH))])])
    CH = canvas.shape[0]
    # 거리 보정
    if calib_d is not None:
        put_kr("CAM0(노트북)에서 1m에 서서 정면 보기", (20, CH - 30), (0, 255, 255), 26)
        if now > calib_until:
            if len(calib_d) > 5:
                fx0 = (frames[0].shape[1] / 2) / math.tan(math.radians(hfovs[0] / 2))
                face_cm = 100.0 * float(np.median(calib_d)) / fx0; print(f"거리 보정: 얼굴폭 {face_cm:.1f}cm")
            calib_d = None
    # 배치도 보정: 물체 차례로 보기 → 카메라마다 gain/bias 따로
    if seq:
        if now > seq["phase_end"]:
            if not seq["collecting"]: seq["collecting"], seq["phase_end"] = True, now + 2.5
            else:
                seq["collecting"], seq["i"], seq["phase_end"] = False, seq["i"] + 1, now + 1.2
                if seq["i"] >= len(objects):
                    msg = []
                    for ci, S in enumerate(seq["samples"]):
                        if len(S) < 3 * len(objects): msg.append(f"{cams[ci].name} 부족"); continue
                        m = fit_mapping(S); calib_maps[ci] = m
                        (OUT / f"gaze_calib_{cams[ci].name}.json").write_text(json.dumps(
                            {"t": now, "mapping": {k: m[k] for k in ("gy", "by", "gp", "bp")},
                             "err_before_deg": m["err_before"], "err_after_deg": m["err_after"]}, ensure_ascii=False, indent=2), encoding="utf-8")
                        msg.append(f"{cams[ci].name} {m['err_before']:.1f}°→{m['err_after']:.1f}°")
                    alerts.insert(0, "보정 완료: " + ", ".join(msg)); seq = None
        if seq:
            put_kr(f"[{seq['i'] + 1}/{len(objects)}] {objects[seq['i']]['name']} 를 바라보세요" + (" (측정 중)" if seq["collecting"] else " (준비)"),
                   (20, CH - 70), (0, 255, 255), 28)
    if val:
        put_kr(f"검증: {val['obj']['name']} 를 계속 보세요 {max(0, val['until'] - now):.1f}s", (20, CH - 70), (0, 255, 255), 28)
        if now > val["until"]:
            n = max(val["n"], 1)
            row = {"t": round(now), "target": val["obj"]["name"], "dist_cm": round(float(np.median(val["dist"])) if val["dist"] else -1),
                   "hit_rate": round(val["hit"] / n, 3), "mean_err_deg": round(float(np.mean(val["errs"])) if val["errs"] else -1, 1),
                   "frames": val["n"], "cams": f"multi{len(cams)}", "best_cam": max(val["cams"], key=val["cams"].get) if val["cams"] else "-"}
            val_rows.insert(0, row); val = None
            if auto is not None: auto["rows"].append(row); auto["next_at"] = now + 1.5
            path = OUT / "validation.csv"; new = not path.exists()
            with open(path, "a", encoding="utf-8") as fh:
                if new: fh.write("t,target,dist_cm,hit_rate,mean_err_deg,frames,cams,best_cam\n")
                fh.write(",".join(str(row[k]) for k in ["t", "target", "dist_cm", "hit_rate", "mean_err_deg", "frames", "cams", "best_cam"]) + "\n")
    if auto is not None:
        auto["fps"].append(fps)
        if val is None and now > auto["next_at"]:
            if auto["queue"]:
                oi = auto["queue"].pop(0)
                val = {"obj": objects[oi], "until": now + 4.0, "n": 0, "hit": 0, "errs": [], "dist": [], "cams": {}}
            else:
                rows = auto["rows"]; mean = lambda xs: sum(xs) / max(len(xs), 1)
                hit = mean([r["hit_rate"] for r in rows]); err = mean([r["mean_err_deg"] for r in rows if r["mean_err_deg"] >= 0])
                summ = {"t": round(now), "cams": len(cams), "areas": len(rows), "hit_rate": round(hit, 3), "mean_err_deg": round(err, 1),
                        "fps": round(mean(auto["fps"]), 1), "device": args.device,
                        "per_target": {r["target"]: r["hit_rate"] for r in rows}}
                with open(OUT / "auto_test.jsonl", "a", encoding="utf-8") as fh: fh.write(json.dumps(summ, ensure_ascii=False) + "\n")
                print("자동 시험 결과:", json.dumps(summ, ensure_ascii=False))
                alerts.insert(0, f"자동 시험 끝 ({len(cams)}대): 평균 일치 {hit:.0%}, 오차 {err:.1f}°, {summ['fps']}fps → runtime/auto_test.jsonl")
                auto = None
        if auto is not None and val is None:
            nxt = objects[auto["queue"][0]]["name"] if auto["queue"] else "-"
            put_kr(f"자동 시험: 다음은 {nxt} (준비)", (20, CH - 70), (0, 255, 255), 28)
    for i, r in enumerate(val_rows[:4]):
        put_kr(f"{r['target']} @{r['dist_cm']}cm 일치 {r['hit_rate']:.0%} 오차 {r['mean_err_deg']}° ({r['best_cam']})", (TW + 10, TH - 110 + 24 * i), (180, 255, 180), 16)
    for i, a in enumerate(alerts[:3]):
        put_kr(a, (20, TH - 60 + 24 * i), (0, 200, 255), 18)
    fps_n += 1
    if now - fps_t > 1: fps, fps_n, fps_t = fps_n, 0, now
    put_kr(f"{fps} fps · 사람 {len(tracked)} · 카메라 {len(cams)} · 검증 대상(1~9): {objects[val_target]['name'] if objects else '-'}  · a: 전체 자동 시험", (TW + 10, 2 * TH - 12), (220, 220, 220), 16)
    if now - last_state > 0.5:
        last_state = now
        with open(OUT / "live_state.json", "w", encoding="utf-8") as fh:
            json.dump({"t": now, "people": [{"id": p.id, "pos_cm": [round(v) for v in p.H],
                                             "yaw": round(angles_of(p.r)[0], 1), "pitch": round(angles_of(p.r)[1], 1),
                                             "looking_at": p.cur, "dwell": {k: round(v, 1) for k, v in p.dwell.items()},
                                             "best_cam": p.best} for p, _, _ in tracked],
                       "totals": {k: round(v, 1) for k, v in totals.items()},
                       "pairs": [{"a": a, "b": b, "n": n} for (a, b), n in pairs.items()],
                       "cams": [c.name for c in cams]}, fh, ensure_ascii=False)
    flush_kr(canvas)
    cv2.imshow("multi_cam_tracker", canvas)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"): break
    if k == ord("r"): totals = {o["name"]: 0.0 for o in objects}; pairs = {}; people_tr.clear()
    if k == ord("d"): calib_d, calib_until = [], now + 2.0
    if k == ord("k") and objects: seq = {"i": 0, "phase_end": now + 1.5, "collecting": False, "samples": [[] for _ in cams]}
    if ord("1") <= k <= ord("9") and k - ord("1") < len(objects): val_target = k - ord("1")
    if k == ord("a") and objects and val is None: auto = {"queue": list(range(len(objects))), "next_at": now + 2.0, "rows": [], "fps": []}
    if k == ord("v") and objects: val = {"obj": objects[val_target], "until": now + 5.0, "n": 0, "hit": 0, "errs": [], "dist": [], "cams": {}}

with open(OUT / "summary.json", "w", encoding="utf-8") as fh:
    json.dump({"totals_sec": {k: round(v, 1) for k, v in totals.items()},
               "co_viewed_pairs": [{"a": a, "b": b, "n": n} for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])]},
              fh, ensure_ascii=False, indent=2)
for g in grabs:
    g.ok = False
    if g.cap is not None: g.cap.release()
cv2.destroyAllWindows()
