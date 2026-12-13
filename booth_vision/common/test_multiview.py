"""다중 카메라 융합 검증. 실행: python test_multiview.py
카메라 3대(가운데 노트북 + 좌우 웹캠, 높이 다름), 기둥 4개 배치(참고 사진 1 같은 부스)에서
'시선 모델이 측면 얼굴일수록 부정확'한 상황을 흉내 내고, 1대 vs 3대 융합 판정 정확도를 비교."""
import math
import numpy as np
from geometry import hit_test, angles_of
from multiview import Cam, fuse

rng = np.random.default_rng(3)
cams = [Cam("CAM0", 0, 0, 0), Cam("CAM1", -80, 40, 0), Cam("CAM2", 80, -30, 0)]
# 기둥 4개 × 위/아래 패널 = 8개 영역 (위아래 판단까지 시험)
objs = []
for i, x in enumerate([-120, -40, 40, 120]):
    for j, y in enumerate([55, -25]):
        objs.append(dict(name=f"P{i+1}{'상하'[j]}", x=x, y=y, d=0, w=35, h=35))

def observe(cam, H, r_true):
    """카메라가 보는 측정값: 얼굴이 카메라를 정면으로 볼수록 오차 작음(정면 4°, 옆얼굴 최대 ~16°)."""
    hl = cam.to_local_point(H)
    rl = cam.R.T @ r_true
    y, p = angles_of(rl)
    v = cam.P - H; fr = float(np.dot(r_true, v / np.linalg.norm(v)))
    s = 6 + 14 * (1 - max(fr, 0))
    y_m, p_m = y + rng.normal(0, s), p + rng.normal(0, s * 1.5)          # 위아래가 더 부정확(실측에서 확인)
    hl_m = hl * (1 + rng.normal(0, 0.08))                                # 얼굴 크기로 잰 거리 오차 8%
    Hm, rm = cam.to_booth(hl_m, y_m, p_m)
    return {"H": Hm, "r": rm, "face_px": 12000 / np.linalg.norm(hl), "dist": float(np.linalg.norm(hl))}

def trial(use):
    ok = n = ud = 0
    for _ in range(400):
        H = np.array([rng.uniform(-100, 100), rng.uniform(25, 45), rng.uniform(100, 170)])
        o = objs[rng.integers(len(objs))]
        r = np.array([o["x"], o["y"], o["d"]]) - H; r /= np.linalg.norm(r)
        obs = [dict(cam=i, **observe(cams[i], H, r)) for i in use]
        p = fuse(obs, cams)[0]
        hit, _ = hit_test(p["H"], p["r"], objs, 10)
        ok += hit is not None and hit["name"] == o["name"]; n += 1
        ud += hit is not None and hit["name"][-1] == o["name"][-1]          # 위/아래만 맞았나
    return ok / n, ud / n

(a1, u1), (a3, u3) = trial([0]), trial([0, 1, 2])
print(f"8개 영역(기둥4×상하) 판정 정확도: 카메라 1대 {a1:.0%} → 3대 융합 {a3:.0%}")
print(f"  그중 위/아래 판정:              카메라 1대 {u1:.0%} → 3대 융합 {u3:.0%}")
assert a3 > a1 + 0.08 and u3 > u1
print("모든 검사 통과")

# 회전 규약: yaw +30이면 렌즈가 X+ 쪽, aim_angles로 돌린 카메라는 그 지점을 정면(로컬 x=y=0)으로 본다
from multiview import aim_angles, cams_from_layout
c = Cam("CAM9", 0, 0, 0, 30, 0); assert c.R @ np.array([0, 0, 1.0]) @ np.array([1, 0, 0]) > 0.4
yw, pt = aim_angles((-80, 40, 0), (0, 35, 130)); c = Cam("CAM1", -80, 40, 0, yw, pt)
loc = c.to_local_point((0, 35, 130)); assert abs(loc[0]) < 1e-6 and abs(loc[1]) < 1e-6 and loc[2] > 0
cs, tg = cams_from_layout([{"name": "CAM1", "x": -80, "y": 40, "d": 0}, {"name": "A", "x": 0, "y": 0, "d": 0}])
assert [k.name for k in cs] == ["CAM0", "CAM1"] and [t["name"] for t in tg] == ["A"]
print("회전·자동조준 검사 통과")

# 가까운 두 사람이 모두 연결 반경에 들어와도 다른 카메라의 이웃과 뒤섞이지 않는다.
neighbors = [
    dict(cam=ci, H=np.array([x, 20., 160.]), r=np.array([0., 0., -1.]), face_px=area, dist=160.)
    for ci, x, area in [(0, 0., 100), (0, 34., 90), (1, 32., 80), (1, 2., 70)]
]
groups = fuse(neighbors, cams, link_cm=55)
assert len(groups) == 2
assert np.allclose([p["H"][0] for p in groups], [1., 33.])
print("근접 관람객 카메라 연결 검사 통과")
