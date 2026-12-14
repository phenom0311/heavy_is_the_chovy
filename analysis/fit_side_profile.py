"""Fit and compare lateral yaw calibration on local single-view, single-person clips.

Run after env.bat. Labels never enter inference. No frames or landmarks are saved.
Each fold fits numbers on other clips only. Window boundaries and the modelling
choices were informed by these same clips, so this is a development comparison.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "booth_vision" / "gaze"), str(ROOT / "web")]
from board_scene import load_scene
from engine import GazeService, MultiPersonTracker, estimate_head_pnp_and_pose, gaze_local_angles
from gaze_calib import angle_between, target_angles
from geometry import ray_from_angles
from side_profile import fit_side_profile


@dataclass
class Clip:
    name: str
    fps: float
    frames: list
    zones: list
    intervals: list


def read_clip(detector, folder, entry, windows):
    name = entry["file"]
    scene = load_scene(ROOT / "web" / "scenes" / Path(entry["scene"]).name)
    zones = scene["zones"]
    targets = {z["name"]: z for z in zones}
    intervals = [(a, b, targets[str(t)]) for (a,b), t in zip(windows, entry["truth"], strict=True)]
    cap = cv2.VideoCapture(str(folder / Path(name).name))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            h, w = image.shape[:2]
            if w > 960:
                image = cv2.resize(image, (960, int(h*960/w)), interpolation=cv2.INTER_AREA)
                h, w = image.shape[:2]
            faces = detector.detect(image)
            if len(faces) != 1:
                frames.append(None)
                continue
            d = faces[0]
            fx = max(w, h)*.5/math.tan(math.radians(35))
            pos, yaw, pitch = estimate_head_pnp_and_pose(d["box"], d["landmarks"], w, h, fx)
            frames.append((pos, yaw, pitch, d["p0"], d["p1"], d["score"]))
    finally:
        cap.release()
    if not frames or fps <= 0 or not all(0 <= a < b <= len(frames)/fps for a,b,_ in intervals):
        raise ValueError(f"Check source video and intervals for {name}")
    return Clip(name, fps, frames, zones, intervals)


def anchors(clip):
    for a, b, zone in clip.intervals:
        samples = []
        for i, frame in enumerate(clip.frames):
            if frame is None or not a <= i/clip.fps < b:
                continue
            pos, hy, hp, p0, p1, score = frame
            if hy is None or hp is None or score < .7:
                continue
            raw, _ = gaze_local_angles(p0, p1)
            samples.append((raw, target_angles(pos, zone)[0], hy))
        if len(samples) >= max(3, .5*(b-a)*clip.fps):
            measured, expected, head = np.median(samples, axis=0)
            if abs(head)>25 and measured*head>0:
                yield float(measured), float(expected)


def predict(frames, fps, zones, profile):
    # No file name, clock labels or target sequence are available to this loop.
    tracker = MultiPersonTracker(zones, tol_deg=0)
    output = []
    for i, frame in enumerate(frames):
        obs = []
        if frame is not None:
            pos, hy, hp, p0, p1, score = frame
            yaw, pitch = gaze_local_angles(p0, p1, head_yaw=hy, head_pitch=hp,
                                           side_assist=True, side_profile=profile)
            obs.append(dict(H=pos, r=ray_from_angles(yaw,pitch), best_cam=0, members=[dict(score=score)]))
        people = tracker.step(obs, [], i/fps, dt=1/fps)["people"]
        output.append(next((p for p in people if p["visible"]), None))
    return output


def measure(clip, output):
    hits, err, jitter, windows = [], [], [], []
    for a, b, zone in clip.intervals:
        batch = [p for i,p in enumerate(output) if a<=i/clip.fps<b]
        correct = [bool(p and p["looking_at"]==zone["name"]) for p in batch]
        hits.extend(correct)
        windows.append(f"{sum(correct)}/{len(batch)}")
        for p in batch:
            if p:
                err.append(angle_between(p["pos_cm"], p["yaw"], p["pitch"], zone))
                jitter.append(p["jitter_deg"])
    sequence, previous, length = [], None, 0
    for p in output:
        key = (p["id"], p["looking_at"]) if p and p["looking_at"] and p["ang_err"]==0 else None
        length = length+1 if key==previous else 1
        previous = key
        if key and length>=max(3,math.ceil(.3*clip.fps)) and sequence[-1:]!=[key[1]]:
            sequence.append(key[1])
    return dict(weak_window_hit_pct=round(float(np.mean(hits))*100,1), counts=windows,
                center_deg=round(float(np.mean(err)),2) if err else None,
                jitter_median_deg=round(float(np.median(jitter)),2) if jitter else None,
                stable_sequence=sequence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=Path(__file__).with_name("gaze_windows.json"))
    parser.add_argument("--save", action="store_true", help="Write pooled gain and offset to the local models directory")
    args = parser.parse_args()
    folder = ROOT / "web" / "samples"
    windows = json.loads(args.windows.read_text(encoding="utf8"))["clips"]
    index = {e["file"]: e for e in json.loads((folder/"index.json").read_text(encoding="utf8"))}
    detector = GazeService().detector()
    clips = [read_clip(detector,folder,index[name],bounds) for name,bounds in windows.items()]
    pairs = {c.name:list(anchors(c)) for c in clips}
    pooled = fit_side_profile([p for group in pairs.values() for p in group])
    print("Pooled", pooled)
    for clip in clips:
        others = [p for k, group in pairs.items() if k!=clip.name for p in group]
        profiles = {"baseline":None, "pooled":pooled}
        if len(others)>=2:
            try:
                profiles["other_clips"] = fit_side_profile(others)
            except ValueError:
                print("Insufficient side targets for held-out comparison",clip.name)
        for mode, profile in profiles.items():
            out = predict(clip.frames,clip.fps,clip.zones,profile)
            print(clip.name,mode,json.dumps(measure(clip,out)))
    if args.save:
        pooled.save()
        print("Saved calibration. Restart the local server to reload.")


if __name__ == "__main__":
    main()
