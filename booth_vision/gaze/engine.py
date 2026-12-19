"""고성능 다인원 · 다중 카메라 실시간 시선 추적 엔진 (L2CS-Net + RetinaFace + 3D 레이 판정).

주요 개선:
1. GPU 배치 추론(CUDA)으로 여러 명의 얼굴/시선을 한 번에 처리 (CPU 자동 폴백)
2. 고개 회전에 강한 3D 머리 거리 추정 (얼굴 높이·종횡비 보정으로 옆을 볼 때 Z 튐 방지)
3. 1 Euro 적응형 필터 + 속도 기반 다인원 ID 추적 (교차/일시 가림에도 ID·경로 유지)
4. 3D 포스터 직사각형 교점 판정(hit_test_3d) + 경계 히스테리시스
5. 로컬 웹캠(1~N대) · 브라우저 프레임 · 녹화 영상 파일을 동일 엔진으로 분석
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

COMMON = Path(__file__).resolve().parents[1] / "common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from geometry import angles_of, hit_test_3d, ray_from_angles
from gaze_calib import angle_between, apply_mapping, fit_mapping
from multiview import Cam, cams_from_layout, fuse
if __package__:
    from .side_profile import SideProfile
else:
    from side_profile import SideProfile

BV = Path(__file__).resolve().parents[1]
ROOT = BV.parent
RUNTIME = BV / "runtime"
RUNTIME.mkdir(exist_ok=True)
DEFAULT_WEIGHTS = ROOT / "models" / "L2CSNet_gaze360.pkl"


# ------------------------------------------------------------------ One-Euro 필터
class _LowPass:
    def __init__(self):
        self.y = None

    def apply(self, x: np.ndarray, alpha: float) -> np.ndarray:
        if self.y is None:
            self.y = x.copy()
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


def _alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class OneEuroVec:
    """정지 시 흔들림을 크게 줄이고, 빠른 시선 이동에는 지연 없이 따라가는 적응형 필터."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.04, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_f = _LowPass()
        self.dx_f = _LowPass()
        self.last_t: float | None = None

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self.last_t is None or self.x_f.y is None:
            self.last_t = t
            self.dx_f.apply(np.zeros_like(x), 1.0)
            return self.x_f.apply(x, 1.0)
        dt = max(1e-3, min(0.5, t - self.last_t))
        self.last_t = t
        dx = (x - self.x_f.y) / dt
        edx = self.dx_f.apply(dx, _alpha(dt, self.d_cutoff))
        speed = float(np.linalg.norm(edx))
        cutoff = self.min_cutoff + self.beta * speed
        return self.x_f.apply(x, _alpha(dt, cutoff))


# ------------------------------------------------------------------ L2CS-Net + RetinaFace 감지기
class _CudaForward:
    """입력 형태별로 추론만 캡처한다. 결과 텐서는 다음 호출 전까지 사용한다."""

    def __init__(self, forward, limit=2):
        self.forward = forward
        self.graphs = {}
        self.limit = limit
        self.enabled = True

    def __call__(self, x):
        if not self.enabled or not x.is_cuda:
            return self.forward(x)
        key = (x.device, x.dtype, tuple(x.shape), x.stride())
        if key not in self.graphs:
            if len(self.graphs) >= self.limit:
                return self.forward(x)
            try:
                stream = torch.cuda.Stream(device=x.device)
                stream.wait_stream(torch.cuda.current_stream(x.device))
                with torch.cuda.stream(stream):
                    buf = x.clone()
                    for _ in range(3):
                        self.forward(buf)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                    outputs = self.forward(buf)
                self.graphs[key] = (graph, buf, outputs)
            except RuntimeError as exc:
                self.enabled = False
                print("CUDA graph unavailable:", str(exc).splitlines()[0])
                return self.forward(x)
        graph, buf, outputs = self.graphs[key]
        try:
            buf.copy_(x)
            graph.replay()
        except RuntimeError:
            self.enabled = False
            return self.forward(x)
        return outputs


class L2CSDetector:
    """안전한 배치 L2CS-Net + RetinaFace 추론기 (CUDA:0 / CPU 자동 지원)."""

    def __init__(self, weights: Path | str = DEFAULT_WEIGHTS, conf_thresh: float = 0.45, min_face: int = 24):
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"L2CS 가중치가 없습니다: {self.weights}")
        self.conf_thresh = conf_thresh
        self.min_face = min_face
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if self.use_cuda else "cpu")
        self._lock = threading.Lock()

        from l2cs.utils import getArch
        from face_detection import RetinaFace

        self.model = getArch("ResNet50", 90)
        sd = torch.load(self.weights, map_location=self.device)
        self.model.load_state_dict(sd)
        self.model.to(self.device).eval()
        self.precise = self.use_cuda
        if self.use_cuda:
            self.model.half().to(memory_format=torch.channels_last)

        self.detector = RetinaFace(gpu_id=0) if self.use_cuda else RetinaFace()
        # 동적 얼굴 선택과 전후처리는 기존 경로에서 실행한다. 재사용 버퍼는 detect 잠금으로 보호한다.
        if self.use_cuda and os.getenv("EYEVIEW_CUDA_GRAPHS", "1") != "0":
            if hasattr(self.detector, "model"):
                self.detector.model = _CudaForward(self.detector.model)
            self.model = _CudaForward(self.model, limit=4)
        self.softmax = nn.Softmax(dim=1)
        self.idx_tensor = torch.arange(90, dtype=torch.float32, device=self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        H, W = frame_bgr.shape[:2]
        # 가로 단체 화면은 작은 얼굴이 384px 축소 때 사라질 수 있다.
        detect_side = 768 if self.use_cuda and W > H else 384
        det_scale = min(1.0, detect_side / max(W, H))
        det_img = cv2.resize(frame_bgr, (int(W * det_scale), int(H * det_scale)), interpolation=cv2.INTER_AREA) if det_scale < 0.99 else frame_bgr
        inv_s = 1.0 / det_scale
        with self._lock:
            faces = self.detector(det_img)
            if not faces:
                return []

            crops, meta = [], []
            for box, landmark, score in faces:
                if float(score) < self.conf_thresh:
                    continue
                x1, y1, x2, y2 = [float(v) * inv_s for v in box]
                lm_scaled = np.asarray(landmark, float) * inv_s
                bw, bh = x2 - x1, y2 - y1
                if bw < self.min_face or bh < self.min_face:
                    continue
                # 고개를 돌려도 눈/머리가 잘리지 않도록 약 12% 여유 패딩
                pad_x, pad_y = bw * 0.12, bh * 0.12
                cx1 = max(0, int(x1 - pad_x))
                cy1 = max(0, int(y1 - pad_y))
                cx2 = min(W, int(x2 + pad_x))
                cy2 = min(H, int(y2 + pad_y))
                if cx2 - cx1 < 12 or cy2 - cy1 < 12:
                    continue
                crop = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
                crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
                crops.append(crop)
                meta.append((np.array([x1, y1, x2, y2], float), lm_scaled, float(score)))

            if not crops:
                return []

            batch = torch.from_numpy(np.stack(crops)).to(self.device, non_blocking=True)
            batch = batch.permute(0, 3, 1, 2).float() / 255.0
            batch = (batch - self.mean) / self.std

            if self.precise:
                # L2CS 원본 입력 해상도. 크롭의 리사이즈는 GPU에서 일괄 처리한다.
                batch = torch.nn.functional.interpolate(batch, size=448, mode="bilinear", align_corners=False)
            gaze_pitch, gaze_yaw = self.model(batch.half() if self.use_cuda else batch)
            p_prob = self.softmax(gaze_pitch.float())
            y_prob = self.softmax(gaze_yaw.float())
            p_deg = (p_prob * self.idx_tensor).sum(dim=1) * 4.0 - 180.0
            y_deg = (y_prob * self.idx_tensor).sum(dim=1) * 4.0 - 180.0
            # 큰 측면 회전 시 L2CS 90-bin이 ±90° 너머(뒤쪽)로 번지는 현상 보정
            p_deg = torch.where(p_deg.abs() > 82.0, torch.sign(p_deg) * 78.0, p_deg)
            p_rad = (p_deg * (math.pi / 180.0)).detach().cpu().numpy()
            y_rad = (y_deg * (math.pi / 180.0)).detach().cpu().numpy()

        out = []
        for (box, lm, sc), p0, p1 in zip(meta, p_rad, y_rad):
            out.append({
                "box": box,
                "landmarks": lm,
                "score": sc,
                "p0": float(p0),
                "p1": float(p1),
            })
        return out


# 표준 인체 계측 5점 3D 얼굴 모델 (cm: 좌/우 눈동자, 코끝, 좌/우 입꼬리)
_FACE_3D_CM = np.array([
    [-3.15, -3.0,  2.8],
    [ 3.15, -3.0,  2.8],
    [ 0.00,  0.0,  0.0],
    [-2.35,  3.3,  2.2],
    [ 2.35,  3.3,  2.2],
], dtype=np.float64)


def estimate_head_pnp_and_pose(box: np.ndarray, landmarks: np.ndarray | None, W: int, H: int, fx: float,
                               face_cm: float = 16.0, flip_x: bool = False, flip_y: bool = False):
    """얼굴 폭 가정과 검출 상자로 머리 위치를 추정한다. PnP는 머리 방향에만 사용한다."""
    x1, y1, x2, y2 = box
    bw = max(float(x2 - x1), 1.0)
    bh = max(float(y2 - y1), 1.0)
    frontal = min(1.0, bw / (0.78 * bh))
    h_equiv = bh / 1.28
    area_equiv = math.sqrt(bw * bh / 1.28)
    eff_px = frontal * area_equiv + (1.0 - frontal) * h_equiv
    dist_box = fx * face_cm / max(eff_px, 1.0)

    cx = (x1 + x2) * 0.5 - W * 0.5
    cy = (y1 + y2) * 0.5 - H * 0.5
    sx = 1.0 if flip_x else -1.0
    sy = 1.0 if flip_y else -1.0
    H_box = np.array([sx * cx * dist_box / fx, sy * cy * dist_box / fx, dist_box], float)

    head_yaw, head_pitch = None, None
    if landmarks is not None and landmarks.shape == (5, 2):
        K = np.array([[fx, 0.0, W * 0.5], [0.0, fx, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        lm64 = np.asarray(landmarks, dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(_FACE_3D_CM, lm64, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(
                _FACE_3D_CM, lm64, K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
            )
        if ok and np.isfinite(tvec).all():
            R, _ = cv2.Rodrigues(rvec)
            fwd = -R[:, 2]
            head_yaw, head_pitch = angles_of(np.array([sx * float(fwd[0]), sy * float(fwd[1]), float(fwd[2])], float))

    return H_box, head_yaw, head_pitch


def estimate_head_local(box: np.ndarray, W: int, H: int, fx: float, face_cm: float = 16.0,
                        flip_x: bool = False, flip_y: bool = False) -> np.ndarray:
    """하위 호환용 래퍼."""
    hl, _, _ = estimate_head_pnp_and_pose(box, None, W, H, fx, face_cm, flip_x, flip_y)
    return hl


def gaze_local_angles(p0: float, p1: float, flip_x: bool = False, flip_y: bool = False,
                      head_yaw: float | None = None, head_pitch: float | None = None, side_assist: bool = False,
                      side_profile: SideProfile | None = None) -> tuple[float, float]:
    """극단적인 측면에서만 선택적으로 같은 방향의 머리 자세를 보조 신호로 쓴다."""
    dx = -math.sin(p0) * math.cos(p1)
    dy = -math.sin(p1)
    dz = -math.cos(p0) * math.cos(p1)
    sx = 1.0 if flip_x else -1.0
    sy = 1.0 if flip_y else -1.0
    gy, gp = angles_of(np.array([sx * dx, sy * dy, dz], float))
    raw_yaw = gy
    if (side_assist and head_yaw is not None and head_pitch is not None
            and 15 <= abs(head_yaw) <= 75 and abs(head_pitch) <= 45
            and gy * head_yaw > 0 and abs(gy) > 35):
        # 두 샘플에서 정한 실험값. 정면, 반대 방향 또는 PnP 실패 시 기존 추정 유지.
        weight = .9 * min(1., (abs(gy) - 35.) / 20.) * min(1., (abs(head_yaw) - 15.) / 5.)
        gy += weight * (head_yaw - gy)
        gp += weight * (head_pitch - gp)
    elif head_yaw is not None and abs(gy) > 52.0:
        w = min(0.45, (abs(gy) - 52.0) / 40.0)
        gy = (1.0 - w) * gy + w * head_yaw
    if (side_assist and side_profile is not None and head_yaw is not None
            and head_pitch is not None and abs(head_pitch) <= 45):
        gy = side_profile.correct(raw_yaw, head_yaw, gy)
    return gy, gp


# ------------------------------------------------------------------ 다인원 추적기
def angular_rms(rays):
    """평균 시선 주변의 구면 각거리 RMS (도)."""
    r = np.asarray(rays, float)
    # 저장된 시선은 소수 네 자리로 반올림돼 있다. 길이 오차가 각도 오차로 섞이지 않게 한다.
    r = r / np.linalg.norm(r, axis=1, keepdims=True).clip(min=1e-9)
    mean = r.mean(axis=0)
    mean /= max(np.linalg.norm(mean), 1e-9)
    angles = np.degrees(np.arccos(np.clip(r @ mean, -1, 1)))
    return float(np.sqrt(np.mean(angles ** 2)))


class VisitorState:
    def __init__(self, vid: int, H: np.ndarray, r: np.ndarray, now: float):
        self.id = vid
        self.H_flt = OneEuroVec(min_cutoff=0.95, beta=0.02)
        self.r_flt = OneEuroVec(min_cutoff=0.85, beta=0.025)
        self.H = self.H_flt.filter(H, now)
        self.r = self.r_flt.filter(r, now)
        self.r /= np.linalg.norm(self.r) + 1e-9
        self.recent = [(now, self.r.copy())]
        self.last_observation = H.copy()
        self.base_ray = self.r.copy()
        self.mapping = None
        self.bank = []
        self.stable_since = now
        self.focus_time = 0.0
        self.r_hist: list[tuple[float, np.ndarray]] = [(now, self.r.copy())]
        self.vel = np.zeros(3, float)
        self.first_seen = now
        self.last_seen = now
        self.last_hit_t = now
        self.cur: str | None = None
        self.cur_since = now
        self.dwell: dict[str, float] = {}
        self.counted_zones: set[str] = set()
        self.alerted: set[str] = set()
        self.seq: list[str] = []
        self.best_cam = "CAM0"
        self.head_dir = None
        self.hit_pt: list[float] | None = None
        self.ang_err: float = 0.0
        self.ang_vel: float = 0.0
        self.jitter_deg: float = 0.0
        self.gaze_state: str = "FIXATION"
        self.conf: float = 1.0


def _is_cam_zone(o: dict) -> bool:
    nm = str(o.get("name", "")).strip()
    return bool(o.get("cam")) or nm == "카메라" or nm.upper().startswith("CAM")


class MultiPersonTracker:
    """실시간 전시 환경용 다인원 3D 시선 추적 · 통계 집계기."""

    def __init__(self, objects: list[dict] | None = None, tol_deg: float = 12.0, alert_sec: float = 6.0):
        self.objects: list[dict] = [o for o in (objects or []) if not _is_cam_zone(o)]
        self.tol_deg = tol_deg
        self.alert_sec = alert_sec
        self.next_id = 1
        self.visitors: dict[int, VisitorState] = {}
        self.totals: dict[str, float] = {o["name"]: 0.0 for o in self.objects}
        self.unique_counts: dict[str, int] = {o["name"]: 0 for o in self.objects}
        self.fixations: dict[str, int] = {o["name"]: 0 for o in self.objects}
        self.pairs: dict[tuple[str, str], int] = {}
        self.transitions: dict[tuple[str, str], int] = {}
        self.alerts: list[dict] = []
        self.heatmap: list[dict] = []
        self.total_visitors = 0
        self.last_t: float | None = None
        self.stabilize = True

    def set_objects(self, objects: list[dict]):
        self.objects = [o for o in objects if not _is_cam_zone(o)]
        for o in self.objects:
            self.totals.setdefault(o["name"], 0.0)
            self.unique_counts.setdefault(o["name"], 0)
            self.fixations.setdefault(o["name"], 0)

    def reset_stats(self):
        self.next_id = 1
        self.visitors.clear()
        self.totals = {o["name"]: 0.0 for o in self.objects}
        self.unique_counts = {o["name"]: 0 for o in self.objects}
        self.fixations = {o["name"]: 0 for o in self.objects}
        self.pairs.clear()
        self.transitions.clear()
        self.alerts.clear()
        self.heatmap.clear()
        self.total_visitors = 0
        self.last_t = None

    @staticmethod
    def _head_direction(person):
        # 렌더링용 머리 방향. 응시 판정과 개인 보정에는 사용하지 않는다.
        return next((m.get("head_dir") for m in person["members"]
                     if m.get("cam") == person["best_cam"]), None)

    def step(self, fused: list[dict], cams: list[Cam], now: float, dt: float | None = None) -> dict[str, Any]:
        if dt is None:
            dt = 0.05 if self.last_t is None else max(0.005, min(0.35, now - self.last_t))
        self.last_t = now

        # 1. ByteTrack 2단계 헝가리안 최적 매칭 (ECCV 2022)
        #    - Stage 1: 고신뢰 검출(>=0.70)을 기존 방문객에 3D 예측 위치 기준으로 최적 배정
        #    - Stage 2: 저신뢰/측면 가림 검출(0.45~0.70)을 남은 기존 방문객에 이어붙여 ID 끊김 방지
        #    - 신규 방문객 ID는 고신뢰 검출에서만 생성(오검출 유령 ID 차단)
        # 만료한 ID는 매칭 전에 정리한다. 카메라 재연결 시 타인에게 보정값이 넘어가지 않는다.
        self.visitors = {k: v for k, v in self.visitors.items() if now - v.last_seen <= 2.0}
        active_ids = list(self.visitors)
        high_idx = [i for i, f in enumerate(fused) if max((m.get("score", 0.9) for m in f.get("members", [{}])), default=0.9) >= 0.70]
        low_idx = [i for i in range(len(fused)) if i not in high_idx]
        matched_f, matched_v = set(), set()

        def _hungarian_match(f_indices, gate_cm=75.0):
            rem_v = [vid for vid in active_ids if vid not in matched_v]
            if not f_indices or not rem_v:
                return
            INF = 1e6
            cost = np.full((len(f_indices), len(rem_v)), INF, dtype=float)
            for ri, fi in enumerate(f_indices):
                f = fused[fi]
                for ci, vid in enumerate(rem_v):
                    v = self.visitors[vid]
                    gap_t = min(1.2, now - v.last_seen)
                    pred_H = v.last_observation + v.vel * min(gap_t, .55)
                    d3 = float(np.linalg.norm(pred_H - f["H"]))
                    if d3 < gate_cm:
                        cost[ri, ci] = d3 + 12 * gap_t
            rows, cols = linear_sum_assignment(cost)
            for ri, ci in zip(rows, cols):
                if cost[ri, ci] >= gate_cm:
                    continue
                fi, vid = f_indices[ri], rem_v[ci]
                matched_f.add(fi)
                matched_v.add(vid)
                f = fused[fi]
                v = self.visitors[vid]
                dt_v = max(0.01, now - v.last_seen)
                new_H = v.H_flt.filter(f["H"], now)
                v.last_observation = f["H"].copy()
                v.vel = .7 * v.vel + .3 * np.clip((new_H - v.H) / dt_v, -220, 220)
                v.H = new_H
                r_raw = f["r"] / (np.linalg.norm(f["r"]) + 1e-9)
                if dt_v > .25:
                    v.r_hist.clear()
                    v.recent.clear()
                    v.r_flt = OneEuroVec(.85, .025)
                    v.stable_since = now
                if self.stabilize:
                    # 3프레임 중앙값으로 단발성 이상치를 제거하고 빠른 전환은 바로 따라간다.
                    v.recent = [(t, r) for t, r in v.recent[-2:] if now - t <= .16]
                    v.recent.append((now, r_raw))
                    if len(v.recent) == 3:
                        r_raw = np.median([r for _, r in v.recent], axis=0)
                        r_raw /= np.linalg.norm(r_raw) + 1e-9
                    delta = float(np.linalg.norm(v.base_ray - r_raw))
                    v.r_flt.min_cutoff = .48 + 1.35 * min(1., max(0., (delta - .10) / .25)) ** 2
                r_filt = v.r_flt.filter(r_raw, now)
                v.base_ray = r_filt / (np.linalg.norm(r_filt) + 1e-9)
                v.r = (ray_from_angles(*apply_mapping(v.mapping, *angles_of(v.base_ray)))
                       if v.mapping else v.base_ray)
                v.r_hist = [(t, r) for t, r in v.r_hist if now - t <= .24]
                v.r_hist.append((now, v.r.copy()))
                t_old, r_old = v.r_hist[0]
                span = max(.05, now - t_old)
                v.ang_vel = math.degrees(math.acos(float(np.clip(r_old @ v.r, -1, 1)))) / span
                v.jitter_deg = angular_rms([r for _, r in v.r_hist])
                if v.ang_vel >= 38 or (self.stabilize and v.jitter_deg > 3.2):
                    v.stable_since = now
                v.gaze_state = "FIXATION" if now - v.stable_since >= .08 else "SACCADE"
                v.last_seen = now
                v.best_cam = cams[f["best_cam"]].name if cams else "CAM0"
                v.head_dir = self._head_direction(f)
                v.conf = max(m.get("score", 0.9) for m in f.get("members", [{}]))

        _hungarian_match(high_idx, gate_cm=78.0)
        _hungarian_match(low_idx, gate_cm=62.0)

        for fi in high_idx:
            if fi in matched_f:
                continue
            f = fused[fi]
            vid = self.next_id
            self.next_id += 1
            self.total_visitors += 1
            v = VisitorState(vid, f["H"], f["r"], now)
            v.best_cam = cams[f["best_cam"]].name if cams else "CAM0"
            v.conf = max(m.get("score", 0.9) for m in f.get("members", [{}]))
            v.gaze_state = "SACCADE"
            v.head_dir = self._head_direction(f)
            self.visitors[vid] = v
            matched_v.add(vid)

        # 검출이 사라지면 ID만 잠시 보존하고 응시 통계와 판정은 중지한다.
        people_out = []
        for vid, v in sorted(self.visitors.items()):
            visible = vid in matched_v
            if not visible and now - v.last_seen >= .45:
                v.cur = None
                v.focus_time = 0
                continue
            if visible:
                hit, ang, hit_pt = hit_test_3d(
                    v.H, v.r, self.objects, tol_deg=self.tol_deg,
                    current_name=v.cur if self.tol_deg > 0 else None, hyst_deg=2.5
                )
            else:
                hit, ang, hit_pt = None, 180.0, None

            name = hit["name"] if visible and hit is not None and v.gaze_state == "FIXATION" else None
            v.hit_pt = [round(float(x), 1) for x in hit_pt] if name and hit_pt is not None else None
            v.ang_err = round(float(ang), 1)
            is_fix = visible and v.gaze_state == "FIXATION"
            if name != v.cur and visible:
                v.focus_time = 0
            if name:
                v.focus_time += dt

            if name and is_fix:
                v.dwell[name] = v.dwell.get(name, 0.0) + dt
                self.totals[name] = self.totals.get(name, 0.0) + dt
                if v.dwell[name] >= 0.4 and name not in v.counted_zones:
                    v.counted_zones.add(name)
                    self.unique_counts[name] = self.unique_counts.get(name, 0) + 1
                if visible and v.hit_pt is not None and now - v.last_hit_t >= 0.25:
                    v.last_hit_t = now
                    self.heatmap.append({"p": v.hit_pt, "z": name, "t": round(now, 2)})
                    if len(self.heatmap) > 450:
                        self.heatmap = self.heatmap[-450:]

            if name != v.cur and is_fix:
                if name:
                    self.fixations[name] = self.fixations.get(name, 0) + 1
                    if v.seq and v.seq[-1] != name:
                        tr = (v.seq[-1], name)
                        self.transitions[tr] = self.transitions.get(tr, 0) + 1
                        pk = tuple(sorted(tr))
                        self.pairs[pk] = self.pairs.get(pk, 0) + 1
                    if not v.seq or v.seq[-1] != name:
                        v.seq.append(name)
                v.cur = name
                v.cur_since = now

            if name and v.focus_time >= self.alert_sec and name not in v.alerted:
                v.alerted.add(name)
                self.alerts.insert(0, {
                    "t": round(now, 2),
                    "person": v.id,
                    "object": name,
                    "sec": round(v.focus_time, 1),
                    "msg": f"#{v.id} 관람객이 '{name}'을(를) {v.focus_time:.0f}초째 집중 응시 중",
                })
                self.alerts = self.alerts[:8]

            yaw, pitch = angles_of(v.r)
            people_out.append({
                "id": v.id,
                "pos_cm": [round(float(x), 1) for x in v.H],
                "yaw": round(float(yaw), 1),
                "pitch": round(float(pitch), 1),
                "ray": [round(float(x), 4) for x in v.r],
                "head_dir": v.head_dir,
                "hit_cm": v.hit_pt,
                "ang_err": v.ang_err,
                "ang_vel": round(float(v.ang_vel), 1),
                "jitter_deg": round(float(v.jitter_deg), 2),
                "gaze_state": v.gaze_state,
                "looking_at": name,
                "calibrated": v.mapping is not None,
                "cur_sec": round(v.focus_time, 1) if name else 0.0,
                "dwell": {k: round(val, 1) for k, val in v.dwell.items()},
                "seq": list(v.seq[-12:]),
                "best_cam": v.best_cam,
                "visible": visible,
            })

        return {
            "t": round(now, 3),
            "people": people_out,
            "active_count": len(matched_v),
            "total_visitors": self.total_visitors,
            "totals": {k: round(val, 1) for k, val in self.totals.items()},
            "unique_counts": dict(self.unique_counts),
            "fixations": dict(self.fixations),
            "pairs": [{"a": a, "b": b, "n": n} for (a, b), n in sorted(self.pairs.items(), key=lambda x: -x[1])],
            "transitions": [{"from": a, "to": b, "n": n} for (a, b), n in sorted(self.transitions.items(), key=lambda x: -x[1])[:12]],
            "alerts": list(self.alerts[:5]),
            "heatmap": list(self.heatmap[-300:]),
        }


# ------------------------------------------------------------------ 카메라 탐지 & 다중 카메라 세션
def probe_cameras(max_idx: int = 5) -> list[dict[str, Any]]:
    backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("AUTO", cv2.CAP_ANY)]
    found = []
    for idx in range(max_idx + 1):
        for bname, be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            ok, f = False, None
            for _ in range(15):
                ok, f = cap.read()
                if ok and f is not None and f.mean() > 2:
                    break
                f = None
                time.sleep(0.03)
            cap.release()
            if f is not None:
                found.append({"id": idx, "backend": bname, "w": int(f.shape[1]), "h": int(f.shape[0])})
                break
    return found


def open_cam_capture(idx: int, width: int = 960, height: int = 540, *,
                     named: bool = False) -> cv2.VideoCapture | None:
    if named:
        # DirectShow can number devices differently. Open the requested MSMF mode once.
        cap = cv2.VideoCapture(idx, cv2.CAP_MSMF, [
            cv2.CAP_PROP_FRAME_WIDTH, 1280, cv2.CAP_PROP_FRAME_HEIGHT, 720])
        if cap.isOpened():
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap
        cap.release()
        return None
    backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("AUTO", cv2.CAP_ANY)]
    for _, be in backends:
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        t0 = time.time()
        while time.time() - t0 < 3.0:
            ok, f = cap.read()
            if ok and f is not None and f.mean() > 2:
                return cap
            time.sleep(0.04)
        cap.release()
    return None


class _CamGrabber:
    def __init__(self, idx: int, max_w: int = 960, max_h: int = 540, *, named=False):
        self.idx = idx
        self.max_w = max_w
        self.cap = open_cam_capture(idx, max_w, max_h, named=named)
        self.ok = self.cap is not None
        self._latest: tuple[float, np.ndarray | None] = (0.0, None)
        self._stop = False
        self._thread: threading.Thread | None = None

    def start(self):
        if self.ok:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self):
        while not self._stop and self.ok:
            ok, f = self.cap.read()
            if ok and f is not None:
                if f.shape[1] > self.max_w:
                    nh = int(f.shape[0] * self.max_w / f.shape[1])
                    f = cv2.resize(f, (self.max_w, nh), interpolation=cv2.INTER_AREA)
                self._latest = (time.monotonic(), f)
            else:
                time.sleep(0.01)

    def snapshot(self, now):
        # 취득 시각과 영상을 함께 교체한다. 끊긴 장치의 마지막 얼굴을 재사용하지 않는다.
        stamp, frame = self._latest
        return (stamp, frame) if now - stamp <= .35 else (0.0, None)

    def stop(self):
        self._stop = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class GazeService:
    """웹 서버에서 직접 구동하는 통합 시선 추적 서비스 (실시간 카메라/다중 카메라/영상 파일)."""

    def __init__(self):
        self._detector: L2CSDetector | None = None
        self._det_lock = threading.Lock()
        self.tracker = MultiPersonTracker()
        self.cams: list[Cam] = [Cam("CAM0")]
        self.hfovs: list[float] = [70.0]
        self.flips: list[tuple[bool, bool]] = [(False, False)]
        self.face_cm: float = 16.0
        self.side_assist = False
        self.side_profile = SideProfile.load()
        self.use_side_profile = True
        self.calibs: dict[str, dict[str, float]] = {}
        self.grabbers: list[_CamGrabber] = []
        self.cam_ids: list[int] = []
        self.running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.state_lock = threading.RLock()
        self.latest_state: dict[str, Any] = {"people": [], "totals": {}, "active_count": 0, "fps": 0.0}
        self.latest_preview_jpg: bytes | None = None
        self.privacy_blur = False
        self._calib_job: dict | None = None
        self._verify_job: dict | None = None
        self._result = {}
        self.fps = 0.0

    def detector(self) -> L2CSDetector:
        with self._det_lock:
            if self._detector is None:
                self._detector = L2CSDetector()
            return self._detector

    def configure_scene(self, zones: list[dict], cams_cfg: list[dict] | None = None, tol_deg: float = 12.0):
        self.tracker.set_objects(zones)
        self.tracker.reset_stats()
        self.latest_state = {"people": [], "totals": {}, "active_count": 0, "fps": 0.0}
        self._calib_job = self._verify_job = None
        self._result = {}
        self.tracker.tol_deg = tol_deg
        raw_cams = cams_cfg if cams_cfg is not None else [z for z in zones if str(z.get("name", "")).upper().startswith("CAM")]
        if raw_cams:
            cams, _ = cams_from_layout(raw_cams, aim=(0.0, 35.0, 140.0))
            self.cams = cams
        else:
            self.cams = [Cam("CAM0")]
        while len(self.hfovs) < len(self.cams):
            self.hfovs.append(72.0)
        while len(self.flips) < len(self.cams):
            self.flips.append((False, False))

    def start_cameras(self, cam_ids: list[int], hfovs: list[float] | None = None,
                      flips: list[tuple[bool, bool]] | None = None, privacy_blur: bool = False,
                      named: bool = False):
        self.stop_cameras()
        self.detector()  # 모델 선로딩
        self.privacy_blur = privacy_blur
        self.cam_ids = cam_ids or [0]
        if hfovs:
            self.hfovs = list(hfovs)
        if flips:
            self.flips = list(flips)
        while len(self.cams) < len(self.cam_ids):
            idx = len(self.cams)
            pos = (0.0, 45.0, 0.0) if idx == 1 else (0.0, -30.0, 0.0)
            from multiview import aim_angles
            self.cams.append(Cam(f"CAM{idx}", *pos, *aim_angles(pos, (0.0, 35.0, 140.0))))
        while len(self.hfovs) < len(self.cam_ids):
            self.hfovs.append(70.0)
        while len(self.flips) < len(self.cam_ids):
            self.flips.append((False, False))

        self.grabbers = [_CamGrabber(cid, named=named) for cid in self.cam_ids]
        for g in self.grabbers:
            g.start()
        if not any(g.ok for g in self.grabbers):
            self.stop_cameras()
            raise RuntimeError(f"카메라 {self.cam_ids}를 열 수 없습니다. 다른 앱이 사용 중인지 확인하세요.")
        self.fps = 0.0
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_cameras(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join()
        self._thread = None
        self.latest_preview_jpg = None
        self._calib_job = self._verify_job = None
        for g in self.grabbers:
            g.stop()
        self.grabbers = []
        self._result = {}

    def set_tilt(self, pitch):
        cam = self.cams[0]
        self.cams[0] = Cam(cam.name, *cam.P, cam.yaw, pitch)
        self.tracker.visitors.clear()
        self._calib_job = self._verify_job = None
        self._result = {}

    def _job(self, kind, target, duration, person_id):
        if self._calib_job or self._verify_job:
            raise ValueError("진행 중인 측정이 끝난 뒤 시도하세요.")
        if kind in ("zone", "verify") and not any(o["name"] == target for o in self.tracker.objects):
            raise ValueError("측정할 포스터를 선택하세요.")
        visible = [p for p in self.latest_state["people"] if p.get("visible")]
        if person_id is None and visible:
            person_id = min(visible, key=lambda p: p["pos_cm"][2])["id"]
        if not any(p["id"] == person_id for p in visible):
            raise ValueError("화면에 보이는 관람객을 선택하세요.")
        start = time.time() + .8
        self._result = {}
        return dict(kind=kind, target=target, person=person_id, start=start,
                    end=start + duration, samples=[], frames=0)

    def start_calibration(self, kind, target_zone=None, duration=2., person_id=None):
        if kind == "reset":
            self._calib_job = self._verify_job = None
            self._result = {}
            self.calibs.clear()
            for v in list(self.tracker.visitors.values()):
                v.mapping = None
                v.bank.clear()
                v.r_hist.clear()
            return
        self._calib_job = self._job(kind, target_zone, duration, person_id)

    def start_verify(self, target_zone, duration=3., person_id=None):
        self._verify_job = self._job("verify", target_zone, duration, person_id)

    def process_frames(self, frames: list[np.ndarray], now: float | None = None, dt: float | None = None,
                       build_preview: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        now = time.time() if now is None else now
        det = self.detector()
        obs: list[dict] = []
        per_cam_dets: list[list[dict]] = []

        for ci, fr in enumerate(frames):
            if fr is None:
                per_cam_dets.append([])
                continue
            cam = self.cams[ci] if ci < len(self.cams) else Cam(f"CAM{ci}")
            hfov = self.hfovs[ci] if ci < len(self.hfovs) else 70.0
            fx_flag, fy_flag = self.flips[ci] if ci < len(self.flips) else (False, False)
            H_img, W_img = fr.shape[:2]
            # 세로 영상(9:16 휴대폰 등)에서는 긴 변(H_img)이 화각 70°에 대응하므로 max(W, H) 기준으로 초점거리 추정
            fx = (max(W_img, H_img) * 0.5) / math.tan(math.radians(hfov * 0.5))
            cal = self.calibs.get(cam.name, {"gy": 1.0, "by": 0.0, "gp": 1.0, "bp": 0.0})

            dets = det.detect(fr)
            cdets = []
            for d in dets:
                hl, hy, hp = estimate_head_pnp_and_pose(
                    d["box"], d.get("landmarks"), W_img, H_img, fx, self.face_cm, fx_flag, fy_flag
                )
                yl, pl = gaze_local_angles(d["p0"], d["p1"], fx_flag, fy_flag, head_yaw=hy, head_pitch=hp,
                                           side_assist=self.side_assist,
                                           side_profile=self.side_profile if self.use_side_profile else None)
                Y, P = apply_mapping(cal, yl, pl)
                Hb, rb = cam.to_booth(hl, Y, P)
                head_dir = None
                if hy is not None and hp is not None and abs(hy) <= 82 and abs(hp) <= 65:
                    _, forward = cam.to_booth(hl, hy, hp)
                    head_dir = np.round(forward, 4).tolist()
                o = {
                    "head_dir": head_dir,
                    "cam": ci,
                    "H": Hb,
                    "r": rb,
                    "face_px": float((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])),
                    "dist": float(hl[2]),
                    "hl": hl,
                    "raw": (yl, pl),
                    "box": d["box"],
                    "landmarks": d["landmarks"],
                    "score": d["score"],
                    "p": (d["p0"], d["p1"]),
                }
                obs.append(o)
                cdets.append(o)
            per_cam_dets.append(cdets)

        fused = fuse(obs, self.cams[:max(1, len(frames))], link_cm=55.0) if obs else []
        with self.state_lock:
            state = self.tracker.step(fused, self.cams[:max(1, len(frames))], now, dt=dt)
            self._sample_job(state, now)
        return self._publish(state, frames, per_cam_dets, build_preview, det, started)

    def _sample_job(self, state, now):
        job = self._calib_job or self._verify_job
        if job and now >= job["start"]:
            v = self.tracker.visitors.get(job["person"])
            if now < job["end"]:
                job["frames"] += 1
                if v and v.last_seen == now:
                    job["samples"].append((v.H.copy(), v.base_ray.copy(), v.r.copy()))
            else:
                if job["kind"] == "verify":
                    result = {"verify_result": self._finish_verify(job)}
                    self._verify_job = None
                else:
                    result = {"calib_msg": self._finish_calib(job)}
                    self._calib_job = None
                self._result = dict(result, result_id=job["start"])
        # 한 프레임에만 결과를 내보내면 WebSocket 전송 주기에 따라 누락된다.
        state.update(self._result)

    def _publish(self, state, frames, per_cam_dets, build_preview, det, started):
        state["fps"] = round(self.fps, 1)
        state["cams"] = [c.name for c in self.cams[:max(1, len(frames))]]
        state["device"] = "CUDA GPU" if det.use_cuda else "CPU"
        if build_preview:
            state["offline_cams"] = [name for name, frame in zip(state["cams"], frames) if frame is None]
            preview = self._render_preview(frames, per_cam_dets, state["people"])
        state["process_ms"] = round((time.perf_counter() - started) * 1000, 1)

        with self._lock:
            if build_preview:
                self.latest_preview_jpg = preview or None
            self.latest_state = state
        return state

    def _finish_calib(self, job: dict) -> str:
        v = self.tracker.visitors.get(job["person"])
        rows = job["samples"]
        if not v or len(rows) < max(5, job["frames"] * .65):
            return "보정 실패 · 같은 관람객이 계속 보이도록 해주세요."
        if job["kind"] == "dist":
            dist = np.median([self.cams[0].to_local_point(h)[2] for h, _, _ in rows])
            self.face_cm = float(np.clip(self.face_cm * 100 / max(dist, 10), 10, 25))
            return f"1m 거리 보정 완료 · 기준 폭 {self.face_cm:.1f} cm"
        if job["kind"] == "lens":
            obj = dict(x=0, y=0, d=0, name="CAM0")
            bank = []
        else:
            obj = next(o for o in self.tracker.objects if o["name"] == job["target"])
            bank = [s for s in v.bank if s[3]["name"] != obj["name"]]
        if angular_rms([r for _, r, _ in rows]) > 5:
            return "보정 실패 · 한 지점을 바라보고 다시 시도하세요."
        # 각 표적을 한 번씩 동일 가중치로 반영한다.
        head = np.median([h for h, _, _ in rows], axis=0)
        yaw, pitch = np.median([angles_of(r) for _, r, _ in rows], axis=0)
        bank.append((head, yaw, pitch, obj))
        mapping = fit_mapping(bank)
        if max(abs(mapping["by"]), abs(mapping["bp"])) > 30:
            return "보정 실패 · 방향과 선택한 대상을 확인하세요."
        v.bank, v.mapping = bank, mapping
        v.r_hist.clear()
        v.cur = None
        return f"관람객 #{v.id} 보정 완료 · 기준점 {len(bank)}개"

    def _finish_verify(self, job):
        rows, target = job["samples"], job["target"]
        obj = next((o for o in self.tracker.objects if o["name"] == target), None)
        if not obj or len(rows) < max(5, job["frames"] * .65):
            return dict(ok=False, target=target, msg="측정 실패 · 선택한 관람객이 충분히 보이지 않았어요.")

        def metrics(column):
            rays = [row[column] for row in rows]
            hits = 0
            errors = []
            for (head, _, _), ray in zip(rows, rays):
                hit, _, _ = hit_test_3d(head, ray, self.tracker.objects, tol_deg=0)
                hits += hit is not None and hit["name"] == target
                errors.append(angle_between(head, *angles_of(ray), obj))
            return dict(hit_rate=round(100 * hits / len(rows), 1),
                        mean_err=round(float(np.mean(errors)), 2),
                        jitter_deg=round(angular_rms(rays), 2))

        after = metrics(2)
        return dict(ok=True, target=target, person=job["person"], n=len(rows), frames=job["frames"],
                    before=metrics(1), **after,
                    msg=f"#{job['person']} · {target} 적중률 {after['hit_rate']}%")

    def _render_preview(self, frames: list[np.ndarray], per_cam_dets: list[list[dict]], people: list[dict]) -> bytes:
        # 최대 2대까지 가로로 합쳐 깔끔한 프리뷰 JPEG 생성
        panels = []
        zone_cols = {}
        pal = [(255, 141, 76), (142, 207, 63), (182, 122, 255), (65, 176, 245), (255, 139, 165), (216, 208, 63)]
        for i, o in enumerate(self.tracker.objects):
            zone_cols[o["name"]] = pal[i % len(pal)]

        for ci, fr in enumerate(frames[:2]):
            if fr is None:
                continue
            img = fr.copy()
            fx_flag, _ = self.flips[ci] if ci < len(self.flips) else (False, False)
            dets = per_cam_dets[ci] if ci < len(per_cam_dets) else []
            for d in dets:
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                # 가장 가까운 추적 방문객 찾기
                best_p = None
                best_dist = 1e9
                for p in people:
                    dd = float(np.linalg.norm(np.array(p["pos_cm"]) - d["H"]))
                    if dd < best_dist:
                        best_dist = dd
                        best_p = p
                col = zone_cols.get(best_p["looking_at"], (180, 190, 205)) if best_p and best_p.get("looking_at") else (180, 190, 205)
                if self.privacy_blur:
                    roi = img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    if roi.size:
                        # 원본 크기의 큰 커널은 여러 얼굴에서 프리뷰 지연의 원인이 된다.
                        tiny = cv2.resize(roi, (10, 12), interpolation=cv2.INTER_AREA)
                        tiny = cv2.GaussianBlur(tiny, (5, 5), 1.5)
                        roi[:] = cv2.resize(tiny, (roi.shape[1], roi.shape[0]))
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                p0, p1 = d["p"]
                ccx, ccy = (x1 + x2) // 2, (y1 + y2) // 2
                L = max(36, int((x2 - x1) * 1.4))
                dx = -math.sin(p0) * math.cos(p1)
                dy = -math.sin(p1)
                cv2.arrowedLine(img, (ccx, ccy), (int(ccx + dx * L), int(ccy + dy * L)), col, 3, tipLength=0.22)
                pid = best_p["id"] if best_p else "?"
                tgt = best_p["looking_at"] if best_p and best_p.get("looking_at") else "-"
                lbl = f"#{pid} {tgt} {d['dist']:.0f}cm"
                cv2.rectangle(img, (x1, max(0, y1 - 22)), (min(img.shape[1], x1 + len(lbl) * 10 + 8), y1), (10, 14, 22), -1)
                cv2.putText(img, lbl, (x1 + 4, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
            if fx_flag:
                img = cv2.flip(img, 1)
            if img.shape[1] > 640:
                nh = int(img.shape[0] * 640 / img.shape[1])
                img = cv2.resize(img, (640, nh))
            cam_nm = self.cams[ci].name if ci < len(self.cams) else f"CAM{ci}"
            cv2.putText(img, f"{cam_nm} | {self.fps:.0f} FPS", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 248), 1, cv2.LINE_AA)
            panels.append(img)

        if not panels:
            return b""
        if len(panels) == 2:
            h = min(panels[0].shape[0], panels[1].shape[0])
            panels = [cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h)) for p in panels]
            out = np.hstack(panels)
        else:
            out = panels[0]
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 76])
        return buf.tobytes() if ok else b""

    def _loop(self):
        t0, n = None, 0
        last_seq = None
        next_idle = time.monotonic() + .5
        while self.running:
            now = time.monotonic()
            snapshots = [g.snapshot(now) for g in self.grabbers]
            seq = tuple(stamp for stamp, _ in snapshots)
            frames = [frame for _, frame in snapshots]
            if not any(seq):
                if now >= next_idle:
                    # 빈 관측도 보내야 ID가 만료되고 화면과 보정 타이머가 멈추지 않는다.
                    self.fps = 0.0
                    t0, n, last_seq = None, 0, None
                    self.process_frames(frames)
                    next_idle = now + .2
                time.sleep(.02)
                continue
            if seq == last_seq:
                time.sleep(.003)
                continue
            last_seq = seq
            if not self.running:
                break
            self.process_frames(frames)
            if t0 is None:
                t0 = time.time()
                continue
            n += 1
            if time.time() - t0 >= 1.0:
                self.fps = n / (time.time() - t0)
                t0, n = time.time(), 0

    def analyze_video_file(self, video_path: Path | str, sample_fps: float = 8.0, progress_cb=None) -> dict[str, Any]:
        """녹화 영상 파일을 GPU/CPU 다인원 L2CS 엔진으로 고속 분석해 프레임별 타임라인과 통계를 생성."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
        v_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_f / v_fps if total_f > 0 else 0.0
        step = max(1, int(round(v_fps / sample_fps)))

        tmp_tracker = MultiPersonTracker(self.tracker.objects, tol_deg=self.tracker.tol_deg, alert_sec=self.tracker.alert_sec)
        saved_tracker = self.tracker
        tmp_tracker.stabilize = saved_tracker.stabilize
        self.tracker = tmp_tracker
        frames_out = []
        idx = 0
        dt_step = step / v_fps
        last_heat = -1.0
        try:
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    if fr.shape[1] > 960:
                        nh = int(fr.shape[0] * 960 / fr.shape[1])
                        fr = cv2.resize(fr, (960, nh), interpolation=cv2.INTER_AREA)
                    t_sec = idx / v_fps
                    st = self.process_frames([fr], now=t_sec, dt=dt_step, build_preview=False)
                    frames_out.append({
                        "t": round(t_sec, 2),
                        "people": st["people"],
                        "totals": st["totals"],
                        "active_count": st["active_count"],
                        "heat": [h for h in st["heatmap"] if h["t"] > last_heat],
                    })
                    if st["heatmap"]:
                        last_heat = st["heatmap"][-1]["t"]
                    if progress_cb and total_f > 0:
                        progress_cb(min(1.0, idx / total_f))
                idx += 1
        finally:
            cap.release()
            self.tracker = saved_tracker

        return {
            "duration": round(duration or (frames_out[-1]["t"] + dt_step if frames_out else 1.0), 2),
            "fps": round(v_fps / step, 1),
            "frames": frames_out,
            "summary": {
                "totals": {k: round(v, 1) for k, v in tmp_tracker.totals.items()},
                "unique_counts": dict(tmp_tracker.unique_counts),
                "fixations": dict(tmp_tracker.fixations),
                "total_visitors": tmp_tracker.total_visitors,
                "transitions": [{"from": a, "to": b, "n": n} for (a, b), n in sorted(tmp_tracker.transitions.items(), key=lambda x: -x[1])[:12]],
            },
        }
