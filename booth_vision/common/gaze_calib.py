"""공간 스캔 배치도(booth_layout.json)를 '정답'으로 써서 시선 추정을 보정·검증한다.

왜 필요한가
  - 시선 모델(L2CS 등)은 사람·카메라마다 치우침(bias)이 있고, 큰 각도를 실제보다 작게 내는 경향(gain<1)이 있다.
  - 정면 카메라 화각 추정, 얼굴 크기로 잰 거리에도 오차가 있다.
  → 배치도에 있는 물체 몇 개를 실제로 바라보게 하고, '머리→물체' 정답 각도와 측정 각도를 맞추는 선형 보정을 구한다.
    yaw_true ≈ gy·yaw_meas + by,  pitch_true ≈ gp·pitch_meas + bp
"""
from __future__ import annotations
import math
import numpy as np
from geometry import angles_of, ray_from_angles


def target_angles(head_v, obj):
    return angles_of(np.array([obj["x"], obj["y"], obj["d"]], float) - np.asarray(head_v, float))


def _fit_axis(meas, true, min_spread=8.0):
    meas, true = np.asarray(meas, float), np.asarray(true, float)
    if len(meas) >= 3 and np.ptp(true) >= min_spread:      # 정답 각도가 충분히 퍼져 있을 때만 배율까지 추정
        A = np.c_[meas, np.ones_like(meas)]
        g, b = np.linalg.lstsq(A, true, rcond=None)[0]
        g = float(np.clip(g, 0.6, 2.0))
        b = float(np.median(true - g * meas))
    else:                                    # 각도 범위가 좁으면 치우침만 보정
        g, b = 1.0, float(np.median(true - meas))
    return g, b


def fit_mapping(samples):
    """samples: [(head_v(3,), yaw_meas, pitch_meas, obj), ...] → {"gy","by","gp","bp", "err_before","err_after"}"""
    ty, tp, my, mp = [], [], [], []
    for head, y, p, obj in samples:
        a, b = target_angles(head, obj); ty.append(a); tp.append(b); my.append(y); mp.append(p)
    gy, by = _fit_axis(my, ty)
    gp, bp = _fit_axis(mp, tp)
    m = {"gy": gy, "by": by, "gp": gp, "bp": bp}
    m["err_before"] = mean_angle_error(samples, {"gy": 1, "by": 0, "gp": 1, "bp": 0})
    m["err_after"] = mean_angle_error(samples, m)
    return m


def apply_mapping(m, yaw, pitch):
    return m["gy"] * yaw + m["by"], m["gp"] * pitch + m["bp"]


def angle_between(head, yaw, pitch, obj):
    v = np.array([obj["x"], obj["y"], obj["d"]], float) - np.asarray(head, float)
    v /= np.linalg.norm(v) + 1e-9
    return math.degrees(math.acos(float(np.clip(v @ ray_from_angles(yaw, pitch), -1, 1))))


def mean_angle_error(samples, m):
    errs = [angle_between(h, *apply_mapping(m, y, p), o) for h, y, p, o in samples]
    return float(np.mean(errs)) if errs else float("nan")
