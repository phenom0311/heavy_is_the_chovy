"""녹화 영상 → 시선 타임라인 (실시간 시선 추적과 같은 계산을 영상에 적용)

  1) 카메라 화각: MoGe-2로 영상 한 장면의 카메라 내부값을 추정(없으면 --hfov)
  2) 장면마다 L2CS-Net으로 얼굴·시선 각도 → 얼굴 크기로 거리 → 부스 좌표(cm)의 머리 위치·시선 광선
  3) 공간 스캔 배치도(layout.json)의 구역과 판정(geometry.hit_test) → 지금 보는 구역, 머문 시간

실행: python video_gaze.py 영상.mp4 --layout ../runtime/scene/layout.json --out timeline.json
출력: {"fps", "hfov", "frames":[{"t","box","head","yaw","pitch","look"}], "totals":{구역: 초}}
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import cv2
import numpy as np

BV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BV / "common"))
from geometry import ray_from_angles, angles_of, hit_test


def estimate_hfov(frame_bgr, moge_path=None, device="cpu"):
    """MoGe-2 내부값(이미지 크기로 정규화된 fx) → 가로 화각(도)."""
    import torch
    from moge.model.v2 import MoGeModel
    m = MoGeModel.from_pretrained(moge_path or "Ruicheng/moge-2-vitb-normal").to(device).eval()
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    s = 720 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
    with torch.inference_mode():
        K = m.infer(torch.tensor(img / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1), use_fp16=False)["intrinsics"]
    fxn = float(K[0, 0])
    return math.degrees(2 * math.atan(0.5 / fxn))


def process(video, layout, weights, fps=6.0, hfov=None, face_cm=16.0, tol=12.0, moge_path=None, mirror=False, device="cpu"):
    import torch
    from l2cs import Pipeline
    pipe = Pipeline(weights=Path(weights), arch="ResNet50", device=torch.device(device))
    objs = json.loads(Path(layout).read_text(encoding="utf-8"))["objects"]
    cap = cv2.VideoCapture(str(video)); vfps = cap.get(cv2.CAP_PROP_FPS) or 30; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(vfps / fps))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if hfov is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, f = cap.read()
        hfov = estimate_hfov(f, moge_path, device) if ok else 65.0
    fx = (W / 2) / math.tan(math.radians(hfov / 2))
    sx = 1 if mirror else -1                                  # 영상 오른쪽 = 방문객의 왼쪽(거울 아님)
    frames, totals, prev = [], {o["name"]: 0.0 for o in objs}, None
    yaw_s = pitch_s = None
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        if not ok: break
        t = i / vfps
        try:
            r = pipe.step(f); b = r.bboxes[0]; p0, p1 = float(np.ravel(r.pitch)[0]), float(np.ravel(r.yaw)[0])
        except Exception:
            frames.append({"t": round(t, 2), "box": None, "look": None}); prev = None; continue
        bw = max(b[2] - b[0], 1); dist = fx * face_cm / bw
        cx, cy = (b[0] + b[2]) / 2 - W / 2, (b[1] + b[3]) / 2 - H / 2
        head = np.array([sx * cx * dist / fx, -cy * dist / fx, dist])
        dx, dy, dz = -math.sin(p0) * math.cos(p1), -math.sin(p1), -math.cos(p0) * math.cos(p1)
        yaw, pitch = angles_of(np.array([sx * dx, -dy, dz]))
        yaw_s = yaw if yaw_s is None else 0.6 * yaw_s + 0.4 * yaw   # 실시간과 같은 흔들림 감소
        pitch_s = pitch if pitch_s is None else 0.6 * pitch_s + 0.4 * pitch
        hit, ang = hit_test(head, ray_from_angles(yaw_s, pitch_s), objs, tol)
        look = hit["name"] if hit else None
        if look and prev is not None: totals[look] += t - prev
        prev = t
        frames.append({"t": round(t, 2), "box": [round(float(b[0]) / W, 4), round(float(b[1]) / H, 4), round(float(b[2]) / W, 4), round(float(b[3]) / H, 4)],
                       "arrow": [round(dx, 3), round(dy, 3)],
                       "head": [round(float(v), 1) for v in head], "yaw": round(yaw_s, 1), "pitch": round(pitch_s, 1),
                       "look": look, "off": round(float(ang), 1)})
    cap.release()
    return {"video": Path(video).name, "w": W, "h": H, "fps": fps, "hfov": round(hfov, 1), "duration": round(n / vfps, 2),
            "frames": frames, "totals": {k: round(v, 1) for k, v in totals.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--layout", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=str(BV.parent / "models" / "L2CSNet_gaze360.pkl"))
    ap.add_argument("--fps", type=float, default=6.0); ap.add_argument("--hfov", type=float)
    ap.add_argument("--tol", type=float, default=12.0); ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()
    res = process(a.video, a.layout, a.weights, a.fps, a.hfov, tol=a.tol, mirror=a.mirror)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"화각 {res['hfov']}°, 장면 {len(res['frames'])}개, 구역별 응시: {res['totals']}")
