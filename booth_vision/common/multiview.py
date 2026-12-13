"""여러 대의 카메라(노트북 카메라 + 웹캠 2대 등)를 하나의 부스 좌표계로 합친다.

각 카메라는 부스 좌표(V, cm)에서 위치와 바라보는 방향(yaw, pitch)을 가진다.
  - 위치·방향은 공간 스캔 배치도에서 이름이 "CAM"으로 시작하는 항목으로 지정 (예: CAM0, CAM1, CAM2)
  - CAM0 = 원점(정면 카메라). 방향을 안 적으면 방문객 쪽을 정면으로 본다고 가정 (yaw=0, pitch=0)

핵심 아이디어
  1) 사람마다 카메라별로 '머리 위치'와 '시선 방향'을 얻어 부스 좌표로 변환
  2) 같은 사람끼리 묶기(머리 위치가 가까운 것)
  3) 시선은 '그 사람이 가장 정면으로 바라보는 카메라'의 추정을 크게 반영
     → 시선 모델은 얼굴이 정면일수록 정확하고, 특히 위아래(pitch)는 카메라 높이에 가까운 쪽이 정확하다
  4) 카메라를 서로 다른 높이에 두면 '어느 카메라를 더 정면으로 보나'가 위아래 판단의 강한 단서가 된다
"""
from __future__ import annotations
import math
import numpy as np
from geometry import ray_from_angles, angles_of


def rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """카메라 로컬 V(그 카메라를 원점으로, 그 카메라가 보는 방향이 D+) → 부스 V 회전.
    yaw +: 카메라 렌즈가 방문객의 오른쪽(X+)을 향하도록 돌아감, pitch +: 렌즈가 위를 향함."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    return Ry @ Rx


class Cam:
    def __init__(self, name, x=0.0, y=0.0, d=0.0, yaw=0.0, pitch=0.0):
        self.name, self.P, self.R = name, np.array([x, y, d], float), rot(yaw, pitch)
        self.yaw, self.pitch = yaw, pitch

    def to_booth(self, head_local, yaw_local, pitch_local):
        H = self.P + self.R @ np.asarray(head_local, float)
        r = self.R @ ray_from_angles(yaw_local, pitch_local)
        return H, r / np.linalg.norm(r)

    def to_local_point(self, p_booth):
        return self.R.T @ (np.asarray(p_booth, float) - self.P)


def aim_angles(pos, target):
    """pos에 둔 카메라가 target(방문객이 주로 서는 곳)을 향하게 하는 yaw, pitch(도)."""
    a = np.asarray(target, float) - np.asarray(pos, float); a /= np.linalg.norm(a) + 1e-9
    return math.degrees(math.atan2(a[0], a[2])), math.degrees(math.asin(np.clip(a[1], -1, 1)))


def is_cam(o):
    return str(o.get("name", "")).upper().startswith("CAM")


def cams_from_layout(objects, aim=(0.0, 35.0, 130.0)):
    """배치도에서 CAM* 항목 → 카메라. yaw/pitch를 안 적으면 aim(방문객 위치)을 향한다고 가정."""
    cams = []
    for o in objects:
        if not is_cam(o): continue
        pos = (o["x"], o["y"], o["d"])
        if "yaw" in o or "pitch" in o:
            yw, pt = o.get("yaw", 0.0), o.get("pitch", 0.0)
        else:
            yw, pt = aim_angles(pos, aim) if o["name"].upper() != "CAM0" else (0.0, 0.0)
        cams.append(Cam(o["name"], *pos, yw, pt))
    targets = [o for o in objects if not is_cam(o)]
    if not any(c.name.upper() == "CAM0" for c in cams):
        cams.insert(0, Cam("CAM0"))
    return sorted(cams, key=lambda c: c.name), targets


def frontalness(H, r, cam: Cam):
    """그 사람이 이 카메라를 얼마나 정면으로 보는가(-1~1). 1이면 카메라를 똑바로 봄."""
    v = cam.P - H
    return float(np.dot(r, v / (np.linalg.norm(v) + 1e-9)))


def fuse(obs, cams, link_cm=35.0):
    """obs: [{"cam": idx, "H": (3,), "r": (3,), "face_px": float, "dist": float}, ...]
    → 사람 목록 [{"H", "r", "members", "best_cam", "front": [카메라별 정면도]}]"""
    people = []
    for o in sorted(obs, key=lambda o: -o["face_px"]):
        # 겹치는 연결 반경 안에서는 먼저 들어온 사람보다 가장 가까운 후보를 고른다.
        available = [p for p in people if all(m["cam"] != o["cam"] for m in p["members"])]
        def distance(p):
            return np.linalg.norm(p["H_sum"] / p["wH"] - o["H"])
        p = min(available, key=distance, default=None)
        if p is None or distance(p) >= link_cm:
            p = {"H_sum": np.zeros(3), "wH": 0.0, "members": []}; people.append(p)
        w = 1.0 / max(o["dist"], 30.0)
        p["H_sum"] += w * o["H"]; p["wH"] += w; p["members"].append(o)
    out = []
    for p in people:
        H = p["H_sum"] / p["wH"]
        fr = [frontalness(H, m["r"], cams[m["cam"]]) for m in p["members"]]
        ws = [max(f, 0.05) ** 2 * m["face_px"] for f, m in zip(fr, p["members"])]
        r = sum(w * m["r"] for w, m in zip(ws, p["members"]))
        r = r / (np.linalg.norm(r) + 1e-9)
        best = p["members"][int(np.argmax(fr))]["cam"]
        out.append({"H": H, "r": r, "members": p["members"], "best_cam": best,
                    "front": {cams[m["cam"]].name: round(f, 3) for f, m in zip(fr, p["members"])}})
    return out


def local_target_angles(cam: Cam, head_local, obj):
    """보정용: 그 카메라 로컬 좌표에서 '머리→물체' 정답 각도."""
    o = cam.to_local_point([obj["x"], obj["y"], obj["d"]])
    return angles_of(o - np.asarray(head_local, float))
