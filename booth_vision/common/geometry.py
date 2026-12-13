"""부스 좌표계 공통 계산.

좌표계 V (방문객 기준, 단위 cm)
  - 원점: 정면 카메라 렌즈
  - X: 방문객이 카메라를 마주 볼 때 방문객의 오른쪽 (+)
  - Y: 위 (+)
  - D: 카메라에서 방문객 쪽으로의 거리 (+)
공간 스캔(space_scan_app.py)이 이 좌표로 booth_layout.json을 만들고,
시선 추적(gaze_tracker.py)이 같은 좌표로 시선 광선을 쏘아 제품을 판정한다.
"""
from __future__ import annotations
import json
import math
import numpy as np


# ---------------------------------------------------------------- 바닥 평면
def fit_floor_plane(points: np.ndarray, iters: int = 400, thresh: float = 0.03,
                    up_hint=(0.0, -1.0, 0.0), seed: int = 0):
    """RANSAC으로 바닥 평면을 찾는다. points: (N,3) 미터, OpenCV 카메라 좌표(x 오른쪽, y 아래, z 앞).
    up_hint 방향과 비슷한 법선을 가진 평면 중 가장 '아래쪽'에 있는 큰 평면을 바닥으로 본다.
    반환: (up 단위벡터, 평면 위 한 점)"""
    rng = np.random.default_rng(seed)
    pts = points[np.isfinite(points).all(1)]
    if len(pts) > 60000:
        pts = pts[rng.choice(len(pts), 60000, replace=False)]
    hint = np.asarray(up_hint, float); hint /= np.linalg.norm(hint)
    best, best_score = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if np.dot(n, hint) < 0:
            n = -n
        if np.dot(n, hint) < 0.8:          # 수평에 가까운 평면만
            continue
        d = (pts - a) @ n
        inl = np.abs(d) < thresh
        # 바닥은 대부분의 점보다 아래(= up 반대쪽)에 있음 → 평면 위쪽 점 비율 가산
        above = np.mean(d > thresh)
        score = inl.sum() * (0.5 + above)
        if score > best_score:
            best_score, best = score, (n, a)
    if best is None:
        raise RuntimeError("바닥 평면을 찾지 못했습니다. 바닥이 더 보이게 찍어주세요.")
    n, a = best
    inl = np.abs((pts - a) @ n) < thresh
    q = pts[inl]
    c = q.mean(0)
    u, s, vt = np.linalg.svd(q - c, full_matrices=False)
    n = vt[-1]
    if np.dot(n, hint) < 0:
        n = -n
    return n / np.linalg.norm(n), c


# ---------------------------------------------------------------- 스캔 좌표 → V
class BoothFrame:
    """스캔 카메라 좌표(미터, OpenCV)에서 부스 좌표 V(cm)로 바꾸는 변환."""

    def __init__(self, origin_m: np.ndarray, up: np.ndarray, scan_cam_pos=(0, 0, 0), yaw_adjust_deg: float = 0.0):
        self.O = np.asarray(origin_m, float)
        self.up = np.asarray(up, float) / np.linalg.norm(up)
        v = np.asarray(scan_cam_pos, float) - self.O     # 정면 카메라 → 스캔 카메라(방문객 쪽)
        f = v - np.dot(v, self.up) * self.up
        if np.linalg.norm(f) < 1e-6:
            raise ValueError("스캔 카메라가 정면 카메라 바로 위에 있습니다.")
        f /= np.linalg.norm(f)
        if yaw_adjust_deg:
            f = rotate_about(f, self.up, math.radians(yaw_adjust_deg))
        self.f = f                                        # D 축 (방문객 쪽)
        g = -f                                            # 방문객이 바라보는 방향(카메라 쪽)
        self.right = np.cross(g, self.up)                 # 방문객의 오른쪽 = X 축
        self.right /= np.linalg.norm(self.right)

    def to_v(self, p_m: np.ndarray) -> np.ndarray:
        d = np.asarray(p_m, float) - self.O
        # MoGe가 깊이 결측을 inf로 표시한다. 회전 중 inf * 0이 발생하기 전에 결측으로 통일한다.
        d[np.isinf(d)] = np.nan
        return np.stack([d @ self.right, d @ self.up, d @ self.f], -1) * 100.0


def rotate_about(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return (v * math.cos(ang) + np.cross(axis, v) * math.sin(ang)
            + axis * np.dot(axis, v) * (1 - math.cos(ang)))


# ---------------------------------------------------------------- 물체 요약
def summarize_object(pts_v: np.ndarray):
    """마스크 안 3D 점들(V, cm) → 대표점(중앙값)과 크기(10~90 백분위 폭)."""
    pts_v = pts_v[np.isfinite(pts_v).all(1)]
    if len(pts_v) < 20:
        return None
    c = np.median(pts_v, 0)
    lo, hi = np.percentile(pts_v, 10, 0), np.percentile(pts_v, 90, 0)
    return {"x": float(c[0]), "y": float(c[1]), "d": float(c[2]),
            "w": float(hi[0] - lo[0]), "h": float(hi[1] - lo[1]), "depth": float(hi[2] - lo[2]),
            "n_points": int(len(pts_v))}


# ---------------------------------------------------------------- 시선 판정
def ray_from_angles(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """V 좌표 시선 단위벡터. yaw +: 방문객의 오른쪽, pitch +: 위. 카메라를 정면으로 보면 (0,0,-1)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)])


def angles_of(vec) -> tuple[float, float]:
    x, y, d = vec
    return math.degrees(math.atan2(x, -d)), math.degrees(math.atan2(y, math.hypot(x, d)))


def hit_test(head_v, ray, objects, tol_deg=15.0):
    """시선 광선과 (제품-머리) 방향의 각도 차가 가장 작은 제품. 물체 크기만큼 허용각을 넓힌다."""
    best, best_ang = None, 1e9
    for o in objects:
        v = np.array([o["x"], o["y"], o["d"]]) - head_v
        dist = np.linalg.norm(v)
        if dist < 1e-6:
            continue
        ang = math.degrees(math.acos(np.clip(np.dot(v / dist, ray), -1, 1)))
        size = max(o.get("w", 0), o.get("h", 0)) / 2
        ang_eff = ang - math.degrees(math.atan2(size, dist))   # 물체 가장자리까지 각도
        if ang_eff < best_ang:
            best, best_ang = o, ang_eff
    return (best, best_ang) if best is not None and best_ang <= tol_deg else (None, best_ang)


def _poster_axes(o):
    """포스터/구역의 3D 중심, 가로(right), 세로(up), 법선(normal) 단위벡터를 반환. yaw(도) 선택 지원."""
    yaw = math.radians(float(o.get("yaw", 0.0)))
    # yaw=0이면 포스터는 XY 평면(D=const)에 있고, 앞면 법선은 방문객 쪽(+D)
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], float)
    up = np.array([0.0, 1.0, 0.0], float)
    normal = np.array([math.sin(yaw), 0.0, math.cos(yaw)], float)
    center = np.array([float(o["x"]), float(o["y"]), float(o["d"])], float)
    return center, right, up, normal


def summarize_poster(interior_v, full_v):
    """세로 포스터의 방향은 안쪽 점으로, 크기는 같은 평면에 있는 전체 마스크로 측정한다."""
    inner = interior_v[np.isfinite(interior_v).all(axis=1)]
    result = summarize_object(inner)
    if not result:
        return None
    q1, q3 = np.percentile(inner[:, 0], [25, 75])
    left = np.median(inner[inner[:, 0] <= q1], axis=0)
    right = np.median(inner[inner[:, 0] >= q3], axis=0)
    dx, _, dd = right - left
    if dx < 1:
        return result
    yaw = math.degrees(math.atan2(-dd, dx))
    center, axis, up, normal = _poster_axes(dict(result, yaw=yaw))
    offset = np.median((inner - center) @ normal)
    spread = np.median(np.abs((inner - center) @ normal - offset))
    points = full_v[np.isfinite(full_v).all(axis=1)] - center
    points = points[np.abs(points @ normal - offset) <= max(1.5, 4.5 * spread)]
    if len(points) < 20:
        return result
    lo, hi = np.percentile(np.column_stack((points @ axis, points @ up)), [.5, 99.5], axis=0)
    mid = (hi + lo) / 2
    x, y, d = center + mid[0] * axis + mid[1] * up + offset * normal
    width, height = hi - lo
    return dict(result, x=float(x), y=float(y), d=float(d), yaw=yaw,
                w=float(width), h=float(height))


def hit_test_3d(head_v, ray, objects, tol_deg=12.0, current_name=None, hyst_deg=2.5):
    """실제 3D 직사각형 포스터 면(w x h, 선택 yaw)과 시선 광선의 교점을 계산해 판정한다.
    반환: (best_obj | None, best_edge_ang_deg, hit_point_3d | None)
      - 광선이 포스터 직사각형 내부를 지나면 각도 오차 = 0° (중심과의 각도로 타이브레이크)
      - 밖을 지나면 직사각형 가장자리/모서리까지의 실제 각도(°)를 계산
      - current_name이 주어지면 히스테리시스(hyst_deg)로 경계 떨림 방지
    """
    head_v = np.asarray(head_v, float)
    ray = np.asarray(ray, float)
    rn = np.linalg.norm(ray)
    if rn < 1e-9 or not objects:
        return None, 180.0, None
    ray = ray / rn

    best, best_score, best_ang, best_pt = None, 1e9, 180.0, None
    for o in objects:
        center, right, up, normal = _poster_axes(o)
        hw = max(float(o.get("w", 30.0)) / 2.0, 1.0)
        hh = max(float(o.get("h", 40.0)) / 2.0, 1.0)
        denom = float(np.dot(ray, normal))

        # 광선과 포스터 평면 교점 (방문객이 포스터 앞면에서 바라보므로 denom < 0이 일반적)
        if abs(denom) > 1e-4:
            t = float(np.dot(center - head_v, normal) / denom)
        else:
            t = -1.0

        if t > 5.0:
            p_plane = head_v + t * ray
            rel = p_plane - center
            u = float(np.dot(rel, right))
            v = float(np.dot(rel, up))
            uc = max(-hw, min(hw, u))
            vc = max(-hh, min(hh, v))
            q = center + uc * right + vc * up
            inside = (abs(u) <= hw) and (abs(v) <= hh)
        else:
            # 평면 뒤쪽이거나 평행하면 중심 방향 기준으로 가장자리 근사
            p_plane = None
            q = center
            inside = False

        vq = q - head_v
        dq = np.linalg.norm(vq)
        if dq < 1e-6:
            continue
        ang_edge = 0.0 if inside else math.degrees(math.acos(float(np.clip(np.dot(vq / dq, ray), -1.0, 1.0))))

        vc_vec = center - head_v
        dc = np.linalg.norm(vc_vec) + 1e-6
        ang_center = math.degrees(math.acos(float(np.clip(np.dot(vc_vec / dc, ray), -1.0, 1.0))))

        # 내부 히트면 ang_edge=0, 중심에 가까울수록 우선. 히스테리시스 적용
        score = ang_edge + 0.02 * ang_center
        if current_name and o.get("name") == current_name:
            score -= hyst_deg

        if score < best_score:
            best_score = score
            best = o
            best_ang = ang_edge
            best_pt = p_plane if inside else q

    eff_tol = tol_deg + (hyst_deg if (best is not None and current_name and best.get("name") == current_name) else 0.0)
    if best is not None and best_ang <= eff_tol:
        return best, best_ang, best_pt
    return None, best_ang, best_pt


def load_layout(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["objects"]
