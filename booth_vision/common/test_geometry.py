"""합성 장면으로 좌표 변환과 시선 판정을 검증한다.  실행: python test_geometry.py"""
import numpy as np
from geometry import (fit_floor_plane, BoothFrame, summarize_object, summarize_poster,
                      ray_from_angles, angles_of, hit_test, hit_test_3d)

rng = np.random.default_rng(1)

# 스캔 카메라(OpenCV: x 오른쪽, y 아래, z 앞)가 바닥에서 1.5m 높이, 부스를 약간 내려다봄
tilt = np.radians(15)
R = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])  # 월드→카메라 회전
cam_h = 1.5
def world_to_cam(pw):           # 월드: x 오른쪽, y 위, z 카메라에서 멀어지는 방향, 카메라 위치 (0,1.5,0)
    p = pw - np.array([0, cam_h, 0])
    p = p * np.array([1, -1, 1])  # y 위 → y 아래
    return p @ R.T

# 바닥 점(y=0, z 1~6m)
floor = np.c_[rng.uniform(-3, 3, 20000), np.zeros(20000), rng.uniform(1, 6, 20000)]
# 정면 카메라: 월드 (0, 1.2, 4.0) — 스캔 카메라 쪽(−z)을 바라봄
front = np.array([0.0, 1.2, 4.0])
# 방문객은 스캔 카메라와 같은 방향(정면 카메라 쪽)을 보므로, 방문객의 오른쪽 = 스캔 화면의 오른쪽(+x)
prodA = front + np.array([+0.8, 0.2, 0.0])
prodB = front + np.array([-0.6, -0.3, 0.1])   # 방문객 왼쪽 60cm, 아래 30cm, 카메라 면보다 10cm 뒤
def blob(c, n=500, s=0.05):
    return c + rng.normal(0, s, (n, 3)) * np.array([1, 1, 0.2])

pts_w = np.vstack([floor, blob(prodA), blob(prodB)])
pts_c = world_to_cam(pts_w)

up, p0 = fit_floor_plane(pts_c)
up_true = world_to_cam(np.array([0, cam_h + 1, 0])) - world_to_cam(np.array([0, cam_h, 0]))
up_true /= np.linalg.norm(up_true)
print("바닥 법선 오차(도):", np.degrees(np.arccos(np.clip(up @ up_true, -1, 1))).round(2))

frame = BoothFrame(world_to_cam(front), up)
with np.errstate(invalid="raise"):
    mixed = frame.to_v([world_to_cam(front), [0, 0, np.inf], [np.nan, 0, 1]])
assert np.allclose(mixed[0], 0) and np.isnan(mixed[1:]).all()
a = summarize_object(frame.to_v(world_to_cam(blob(prodA))))
b = summarize_object(frame.to_v(world_to_cam(blob(prodB))))
print("제품A (기대 X=+80, Y=+20, D=0):", {k: round(a[k]) for k in "xyd"})
print("제품B (기대 X=-60, Y=-30, D=-10):", {k: round(b[k]) for k in "xyd"})
assert abs(a["x"] - 80) < 8 and abs(a["y"] - 20) < 8 and abs(a["d"]) < 8
assert abs(b["x"] + 60) < 8 and abs(b["y"] + 30) < 8 and abs(b["d"] + 10) < 8

# 시선 판정: 방문객 머리 (X=-30, Y=40, D=120)에서 제품A를 정확히 바라봄
objs = [dict(name="A", **{k: a[k] for k in "xydwh"}), dict(name="B", **{k: b[k] for k in "xydwh"})]
head = np.array([-30.0, 40.0, 120.0])
yaw, pitch = angles_of(np.array([a["x"], a["y"], a["d"]]) - head)
hit, ang = hit_test(head, ray_from_angles(yaw, pitch), objs)
print("A를 볼 때 판정:", hit["name"], "| yaw", round(yaw), "pitch", round(pitch))
assert hit["name"] == "A"
# 같은 각도로 다른 위치(오른쪽으로 1.4m 이동)에 서면 다른 판정이 나와야 함
hit2, _ = hit_test(head + np.array([140, 0, 0]), ray_from_angles(yaw, pitch), objs)
print("같은 각도·다른 위치 판정:", hit2["name"] if hit2 else "없음")
assert hit2 is None or hit2["name"] != "A"
# 회전된 포스터는 내부를 깎아도 원래 외곽까지 판정한다. 배경은 폭에 포함하지 않는다.
u, v = np.meshgrid(np.linspace(-25, 25, 201), np.linspace(-50, 50, 301))
angle = np.radians(25)
surface = np.stack([u * np.cos(angle), v, -u * np.sin(angle)], axis=-1)
full = np.vstack((surface.reshape(-1, 3), np.tile([90, 0, -90], (3000, 1))))
poster = summarize_poster(surface[20:-20, 20:-20].reshape(-1, 3), full)
assert abs(poster["w"] - 50) < 1 and abs(poster["h"] - 100) < 2
assert abs(poster["yaw"] - 25) < .1
eye = np.array([0., 0., 160.])
assert hit_test_3d(eye, surface[150, 196] - eye, [poster], tol_deg=0)[0] is poster
assert hit_test_3d(eye, surface[150, 200] * 1.1 - eye, [poster], tol_deg=0)[0] is None
print("모든 검사 통과")
