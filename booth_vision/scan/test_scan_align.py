"""공간 스캔 보정 검증(가상 장면): 벽을 35° 비스듬히 찍은 사진에서 A~D 패널을 올가미로 잡고
정면 방향 자동 맞춤 → 일렬(x=-75,-25,25,75 / d 동일)로 돌아오는지, 깊이 배율 20% 오차를 줄자 한 번으로 고치는지 확인.
실행: python test_scan_align.py"""
import sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import space_scan_app as A
H, W, f = 480, 640, 500.0
ang = math.radians(35)                                     # 벽을 35° 비스듬히 찍음
wc = np.array([0.0, 0.0, 3.0])                             # 벽 중심(카메라 앞 3m)
wn = np.array([math.sin(ang), 0, -math.cos(ang)])          # 벽 법선(카메라 쪽)
wx = np.array([math.cos(ang), 0, math.sin(ang)])           # 벽을 따라가는 방향
floor_y = 1.2
ys, xs = np.mgrid[0:H, 0:W]
d = np.stack([(xs - W/2)/f, (ys - H/2)/f, np.ones_like(xs, float)], -1)
tw = (wc @ wn) / (d @ wn); tf = floor_y / np.where(d[...,1] > 1e-6, d[...,1], np.nan)
tw[tw < 0] = np.inf; tf = np.where(np.isfinite(tf) & (tf > 0), tf, np.inf)
t = np.minimum(tw, tf); pts = d * t[..., None]
pts += np.random.default_rng(0).normal(0, 0.01, pts.shape)
st = A.new_state(); st["img"] = np.zeros((H, W, 3), np.uint8); st["pts"] = pts
st["valid"] = np.isfinite(pts).all(-1); st["up"], _ = A.fit_floor_plane(pts[st["valid"]])
def proj(P): return int(P[0]/P[2]*f + W/2), int(P[1]/P[2]*f + H/2)
origin = wc + wn*0.0 + np.array([0, 0.4, 0])               # 벽면 가운데 아래쪽 = 정면 카메라
st["origin_px"] = proj(origin); A.rebuild_frame(st)
for i, nm in enumerate("ABCD"):
    c = wc + wx * (-0.75 + 0.5*i) + np.array([0, -0.1, 0])
    corners = [c + wx*sx*0.12 + np.array([0, sy*0.15, 0]) for sx, sy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    st["poly"] = [proj(q) for q in corners]
    A.confirm_object(nm, st)
show = lambda tag: print(tag, [(o["name"], round(o["x"]), round(o["y"]), round(o["d"])) for o in st["objects"]])
show("비스듬한 그대로:")
r = A.auto_align(st); print(r[2]); show("자동 맞춤 후:  ")
ds = [o["d"] for o in st["objects"]]; xs_ = [o["x"] for o in st["objects"]]
assert np.ptp(ds) < 8, ds
assert all(abs(x - e) < 8 for x, e in zip(xs_, [-75, -25, 25, 75])), xs_
# 크기 보정: 실제보다 20% 작게 복원됐다고 가정
st["pts"] = st["pts"] * 0.8; A.rebuild_frame(st); show("깊이 20% 작게:")
r = A.scale_fix("A", "D", 150, st); print(r[2]); show("크기 보정 후:  ")
assert abs(st["objects"][3]["x"] - st["objects"][0]["x"] - 150) < 3
print("올가미·자동맞춤·크기보정 검사 통과")
