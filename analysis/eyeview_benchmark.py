"""EyeView 추적 속도와 안정성. env.bat 적용 후 python analysis/eyeview_benchmark.py [--camera 0]."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "booth_vision" / "gaze"))
sys.path.insert(0, str(ROOT / "web"))
from board_scene import load_scene
from engine import GazeService, angular_rms, open_cam_capture
from gaze_calib import angle_between
from geometry import angles_of


def evaluate(frames, fps, objects, order):
    # 정답 파일은 순서만 제공한다. 각 구간의 앞뒤 20%를 제외한 등분 가정치.
    windows = np.array_split(np.arange(len(frames)), len(order))
    hits, errors, residuals = [], [], []
    for zone, indices in zip(order, windows):
        obj = next(o for o in objects if o["name"] == str(zone))
        margin = int(len(indices) * .2)
        rays = []
        for i in indices[margin:len(indices)-margin]:
            people = [p for p in frames[i] if p['visible']]
            if len(people) != 1:
                continue
            p = people[0]
            hits.append(p["looking_at"] == str(zone))
            errors.append(angle_between(p["pos_cm"], p["yaw"], p["pitch"], obj))
            rays.append(p["ray"])
        if len(rays) > 1:
            residuals.extend(angular_steps(rays))
    if errors:
        print(f"Equal-time proxy only: n={len(hits)} hit={100*np.mean(hits):.1f}% "
              f"center={np.mean(errors):.2f}deg step RMS={rms(residuals):.2f}deg @{fps:.1f}Hz")


def angular_steps(rays):
    r = np.asarray(rays, float)
    r /= np.linalg.norm(r, axis=1, keepdims=True).clip(min=1e-8)
    return np.degrees(np.arccos(np.clip((r[1:] * r[:-1]).sum(1), -1, 1)))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else float("nan")


def replica_load(service, cap, count):
    """한 영상의 프레임을 메모리에서 복제해 1080p 다인원 처리량만 확인한다."""
    tiles = []
    for _ in range(90):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("At least 90 source frames required")
        tiles.append(cv2.resize(frame, (216, 384)))
    for copies in count:
        service.tracker.reset_stats()
        counts = []
        for i in range(70):
            wall = np.zeros((1080, 1920, 3), dtype=np.uint8)
            for j in range(copies):
                x = 38 + 233*j
                wall[300:684, x:x+216] = tiles[(i + j*3) % len(tiles)]
            if i == 10:
                start = time.perf_counter()
            state = service.process_frames([wall], i/30, 1/30, False)
            if i >= 10:
                counts.append(state["active_count"])
        print(f"Replicas={copies} fps={60/(time.perf_counter()-start):.1f} "
              f"min={min(counts)} peak={max(counts)} IDs={state['total_visitors']}")


def lens_comparison(service, cap):
    """Windows 안내음 두 번 이후 2초 렌즈 보정과 별도 3.2초 평가. 영상은 저장하지 않는다."""
    import winsound
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("No frames")
    service.process_frames([frame], build_preview=False)
    winsound.Beep(750, 240)
    winsound.Beep(1050, 240)
    rows, person, frames = [], None, 0
    try:
        start = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera disconnected")
            t = time.monotonic() - start
            if t >= 7.2:
                break
            state = service.process_frames([frame], build_preview=False)
            if t >= .8 and person is None:
                if state["active_count"] != 1:
                    raise RuntimeError("Exactly one participant required")
                person = next(p["id"] for p in state["people"] if p["visible"])
                service.start_calibration("lens", duration=2., person_id=person)
            if t >= 4:
                frames += 1
                v = service.tracker.visitors.get(person)
                if v and v.mapping and any(p["id"] == person and p["visible"] for p in state["people"]):
                    rows.append((v.H.copy(), v.base_ray.copy(), v.r.copy()))
    finally:
        winsound.Beep(550, 500)
    if len(rows) < max(5, frames * .65):
        raise RuntimeError("Insufficient calibrated samples")
    print(f"CAM0 lens hold: n={len(rows)}/{frames} fps={frames / 3.2:.1f}")
    for k, label in ((1, "Before"), (2, "After")):
        errs = [angle_between(row[0], *angles_of(row[k]), dict(x=0, y=0, d=0)) for row in rows]
        print(f"{label}: mean={np.mean(errs):.2f}deg within 5deg={100*np.mean(np.array(errs)<=5):.1f}% "
              f"jitter RMS={angular_rms([row[k] for row in rows]):.2f}deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int)
    source.add_argument("--replicas", action="store_true", help="3 and 8 copies, no images saved")
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--sample", default="board4z_13243.mp4")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--side-assist", action="store_true", help="Enable experimental profile pose assistance")
    parser.add_argument("--lens", action="store_true", help="Participant looks at CAM0 throughout capture")
    parser.add_argument("--calibrate", action="store_true", help="Compare lens accuracy before/after calibration")
    args = parser.parse_args()
    live = args.camera is not None
    if (args.lens and not live) or (args.calibrate and not args.lens):
        parser.error("Use --camera N --lens [--calibrate]")
    service = GazeService()
    service.side_assist = args.side_assist
    if live:
        service.configure_scene([dict(name="LENS", x=0, y=0, d=0, w=20, h=20)])
    else:
        samples = ROOT / "web" / "samples"
        sample = next(s for s in json.loads((samples / "index.json").read_text(encoding="utf8"))
                      if s["file"] == args.sample)
        sc = load_scene(ROOT / "web" / "scenes" / sample["scene"])
        service.configure_scene(sc["zones"], sc.get("cams"), tol_deg=0)
    detector = service.detector()
    if args.legacy:
        detector.precise = False
        service.tracker.stabilize = False
    cap = open_cam_capture(args.camera) if live else cv2.VideoCapture(str(samples / sample["file"]))
    if cap is None or not cap.isOpened():
        raise RuntimeError("Camera or video unavailable")
    frames = []
    try:
        if args.calibrate:
            return lens_comparison(service, cap)
        if args.replicas:
            return replica_load(service, cap, (3, 8))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("No frames")
        detector.detect(frame)
        if live and args.lens:
            import winsound
            winsound.Beep(750, 240)
            winsound.Beep(1050, 240)
            for _ in range(15):
                cap.grab()
            ok, frame = cap.read()
        start = time.perf_counter()
        while ok:
            now = time.perf_counter() - start if live else len(frames) / fps
            if live and now >= args.seconds:
                break
            state = service.process_frames([frame], now, None if live else 1/fps, build_preview=False)
            frames.append(state["people"])
            ok, frame = cap.read()
        elapsed = time.perf_counter() - start
    finally:
        cap.release()
        if live and args.lens and not args.calibrate:
            import winsound
            winsound.Beep(500, 550)
    observed = [[p for p in row if p["visible"]] for row in frames]
    # 0.5초 비중첩 윈도우의 중앙값. 한 ID가 내내 보인 구간만 계산.
    width = max(2, int(round((len(frames) / elapsed if live else fps) * .5)))
    jitter = []
    for i in range(0, len(observed) - width + 1, width):
        block = observed[i:i + width]
        for p in block[0]:
            rays = [q["ray"] for row in block for q in row if q["id"] == p["id"]]
            if len(rays) == width:
                jitter.append(angular_rms(rays))
    if jitter:
        print(f"Median 0.5s angular RMS={np.median(jitter):.2f}deg (includes motion)")
    steps = []
    for prev, curr in zip(observed, observed[1:]):
        last = {p["id"]: p for p in prev}
        for p in curr:
            if p["id"] in last:
                steps.extend(angular_steps([last[p["id"]]["ray"], p["ray"]]))
    print(f"CUDA={detector.use_cuda} frames={len(frames)} fps={len(frames)/elapsed:.2f} "
          f"detected={sum(bool(row) for row in observed)} IDs={service.tracker.total_visitors} "
          f"peak={max(map(len, observed),default=0)} step RMS={rms(steps):.2f}deg")
    if not live and sample.get("truth"):
        evaluate(frames, fps, service.tracker.objects, sample["truth"])
        from itertools import groupby
        sequence = []
        for target, group in groupby(row[0]["looking_at"] if row else None for row in observed):
            if target and len(list(group)) >= .3 * fps and sequence[-1:] != [target]:
                sequence.append(target)
        print("Stable visits:", sequence, "reference:", sample["truth"])
    elif live and args.lens:
        p0 = next((row[0]["id"] for row in observed if len(row) == 1), None)
        errors = [angle_between(p["pos_cm"], p["yaw"], p["pitch"], dict(x=0,y=0,d=0))
                  for row in observed for p in row if p["id"] == p0]
        if errors:
            print(f"CAM0 assumed target: n={len(errors)} within 5deg={100*np.mean(np.array(errors)<=5):.1f}% "
                  f"mean={np.mean(errors):.2f}deg")


if __name__ == "__main__":
    main()
