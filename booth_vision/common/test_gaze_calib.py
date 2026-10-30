"""보정 수식 검증: 일부러 치우치고(by=-6°) 작게 나오는(gain 0.75) 가짜 시선 모델을 만들어, 보정이 이를 되돌리는지 확인.
실행: python test_gaze_calib.py"""
import numpy as np
from gaze_calib import fit_mapping, target_angles
from geometry import ray_from_angles, hit_test

rng = np.random.default_rng(0)
objs = [dict(name=n, x=x, y=15, d=0, w=40, h=60) for n, x in [("GPUBASE", -90), ("AgentBase", -35), ("ModelBase", 35), ("NADIA-ANE", 90)]]
heads = [np.array([-40, 35, 120.]), np.array([0, 40, 150.]), np.array([50, 30, 110.])]

def fake_model(true_yaw, true_pitch):        # 실제보다 0.75배 작고, 좌로 6° 위로 3° 치우친 모델 + 잡음 2°
    return 0.75 * true_yaw - 6 + rng.normal(0, 2), 0.8 * true_pitch + 3 + rng.normal(0, 2)

samples = []
for h in heads[:1]:                            # 보정은 한 위치에서 물체 4개만 보고 끝냄
    for o in objs:
        ty, tp = target_angles(h, o)
        for _ in range(20):
            y, p = fake_model(ty, tp); samples.append((h, y, p, o))
m = fit_mapping(samples)
print({k: round(v, 2) for k, v in m.items()})
assert m["err_after"] < m["err_before"] / 2

# 다른 위치에서 판정 정확도 비교 (보정 전/후)
def acc(use):
    ok = n = 0
    for h in heads[1:]:
        for o in objs:
            ty, tp = target_angles(h, o)
            for _ in range(30):
                y, p = fake_model(ty, tp)
                if use: y, p = m["gy"] * y + m["by"], m["gp"] * p + m["bp"]
                hit, _ = hit_test(h, ray_from_angles(y, p), objs, 12)
                ok += hit is not None and hit["name"] == o["name"]; n += 1
    return ok / n
a0, a1 = acc(False), acc(True)
print(f"다른 위치 판정 정확도: 보정 전 {a0:.0%} → 보정 후 {a1:.0%}")
assert a1 > a0
print("모든 검사 통과")
